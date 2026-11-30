// Fixed-point GEMV residual calibrator (V2).
//
// Bit-exact with pim_predecoder/hw/fixed_point.py (FixedPointParams.forward).
// All LLR lanes are int8 in units of 1/ANCHOR_SCALE nat (ANCHOR_SCALE = 2);
// the two pre-activations that feed the look-ups are int8 in 1/16 nat.
//
//   acc1[h] = fc1_b[h] + sum_i feat[i] * fc1_w[h][i]          (int32)
//   hid[h]  = relu(requant8(acc1[h], M1, n1))                 (int8, 0..127)
//   acc2[o] = fc2_b[o] + sum_h hid[h] * fc2_w[o][h]
//   z[o]    = requant8(acc2[o], M2, n2)                        (int8, 1/16 nat)
//   accg    = gate_b + sum_i feat[i] * gate_w[i]
//   g       = requant8(accg, Mg, ng)                           (int8, 1/16 nat)
//   delta   = TANH_LUT[z]        = round(ANCHOR_SCALE * c * tanh(z/16/c)), c = 2
//   gate    = SIGMOID_LUT[g]     = round(65535 * sigmoid(g/16))         (Q16)
//   out[o]  = sat8(anchor[o] + ((delta[o] * gate + 2^15) >>> 16))
//
// requant8(acc, M, n) = sat8((acc * M + 2^(n-1)) >>> n), M < 2^15. The six
// requantiser constants come from requant.hex (M1 n1 M2 n2 Mg ng); the two
// look-ups are checkpoint independent and are loaded from the same directory.

// Signed INT8 multiply-accumulate cell (kept for the area model).
module INT8_MAC #(
    parameter ACCUM_BIT = 32
) (
    input  wire signed [7:0]  A,
    input  wire signed [7:0]  B,
    input  wire               ACCUM_RST,
    input  wire               ACCUM_EN,
    output reg  signed [ACCUM_BIT - 1:0] ACCUM
);
    always @(posedge ACCUM_EN or posedge ACCUM_RST) begin
        if (ACCUM_RST)
            ACCUM <= 0;
        else
            ACCUM <= ACCUM + $signed(A) * $signed(B);
    end
endmodule

function automatic signed [7:0] requant8;
    input signed [31:0] acc;
    input [15:0] m;
    input [5:0] n;
    reg signed [47:0] prod;
    reg signed [47:0] rounded;
    reg signed [47:0] shifted;
    begin
        prod = acc * $signed({1'b0, m});
        rounded = (n == 0) ? prod : prod + (48'sd1 <<< (n - 1));
        shifted = rounded >>> n;
        if (shifted > 48'sd127)
            requant8 = 8'sd127;
        else if (shifted < -48'sd128)
            requant8 = -8'sd128;
        else
            requant8 = shifted[7:0];
    end
endfunction

function automatic signed [7:0] relu8;
    input signed [7:0] x;
    begin
        relu8 = (x < 0) ? 8'sd0 : x;
    end
endfunction

// anchor + ((delta * gate + 2^15) >>> 16), saturated to int8.
function automatic signed [7:0] apply_residual;
    input signed [7:0] anchor;
    input signed [7:0] delta;
    input [15:0] gate;
    reg signed [25:0] prod;
    reg signed [25:0] scaled;
    reg signed [9:0] sc10;
    reg signed [9:0] sum;
    begin
        prod = delta * $signed({1'b0, gate});
        scaled = (prod + 26'sd32768) >>> 16;
        sc10 = scaled[9:0];
        sum = anchor + sc10;
        if (sum > 10'sd127)
            apply_residual = 8'sd127;
        else if (sum < -10'sd128)
            apply_residual = -8'sd128;
        else
            apply_residual = sum[7:0];
    end
endfunction

// Sequential fixed-point GEMV MLP: 13 -> 24 (ReLU) -> 3 delta + gate.
// LANES : MAC products evaluated per clock cycle inside one row.
// PIPE  : 1 folds the per-symbol epilogue into the last gate step and
//         captures the next symbol's FEAT_IN in that same cycle.
module GEMV_MLP_CORE #(
    parameter FEAT_NUM = 13,
    parameter HIDDEN = 24,
    parameter OUT_NUM = 3,
    parameter WEIGHT_DIR = "pim_predecoder/rtl/Weights",
    parameter LANES = 1,
    parameter PIPE = 0
) (
    input  wire               CLK,
    input  wire               RST,
    input  wire               START,
    input  wire signed [FEAT_NUM * 8 - 1:0] FEAT_IN,
    input  wire signed [OUT_NUM * 8 - 1:0]  LLR_ANCHOR,
    output reg                DONE,
    output reg  signed [OUT_NUM * 8 - 1:0]  LLR_OUT,
    output reg  [15:0]        GATE_Q16
);
    localparam S_IDLE = 0, S_LOAD = 1, S_FC1 = 2, S_FC2 = 3, S_GATE = 4, S_GATE_APPLY = 5, S_OUT = 6;
    localparam FC1_STEPS = (FEAT_NUM + LANES - 1) / LANES;
    localparam FC2_STEPS = (HIDDEN + LANES - 1) / LANES;
    localparam GATE_STEPS = (FEAT_NUM + LANES - 1) / LANES;
    reg [2:0] state;
    reg [4:0] mac_idx;
    reg [4:0] row_idx;
    reg signed [7:0]  fc1_w [0:HIDDEN * FEAT_NUM - 1];
    reg signed [31:0] fc1_b [0:HIDDEN - 1];
    reg signed [7:0]  fc2_w [0:OUT_NUM * HIDDEN - 1];
    reg signed [31:0] fc2_b [0:OUT_NUM - 1];
    reg signed [7:0]  gate_w [0:FEAT_NUM - 1];
    reg signed [31:0] gate_b [0:0];
    reg        [31:0] rq [0:5];              // M1 n1 M2 n2 Mg ng
    reg signed [7:0]  tanh_lut [0:255];
    reg        [15:0] sigmoid_lut [0:255];
    reg signed [31:0] acc;
    reg signed [7:0] feat [0:FEAT_NUM - 1];
    reg signed [7:0] hidden [0:HIDDEN - 1];
    reg signed [7:0] zq [0:OUT_NUM - 1];
    reg signed [7:0] gate_pre;
    reg signed [31:0] gate_acc_hold;
    integer i;

    initial begin
        $readmemh({WEIGHT_DIR, "/fc1_w.hex"}, fc1_w);
        $readmemh({WEIGHT_DIR, "/fc1_b.hex"}, fc1_b);
        $readmemh({WEIGHT_DIR, "/fc2_w.hex"}, fc2_w);
        $readmemh({WEIGHT_DIR, "/fc2_b.hex"}, fc2_b);
        $readmemh({WEIGHT_DIR, "/gate_w.hex"}, gate_w);
        $readmemh({WEIGHT_DIR, "/gate_b.hex"}, gate_b);
        $readmemh({WEIGHT_DIR, "/requant.hex"}, rq);
        $readmemh({WEIGHT_DIR, "/tanh_lut.hex"}, tanh_lut);
        $readmemh({WEIGHT_DIR, "/sigmoid_lut.hex"}, sigmoid_lut);
    end

    wire [15:0] m1 = rq[0][15:0];
    wire [5:0]  n1 = rq[1][5:0];
    wire [15:0] m2 = rq[2][15:0];
    wire [5:0]  n2 = rq[3][5:0];
    wire [15:0] mg = rq[4][15:0];
    wire [5:0]  ng = rq[5][5:0];

    reg signed [31:0] fc1_lane_sum;
    reg signed [31:0] fc2_lane_sum;
    reg signed [31:0] gate_lane_sum;
    integer l1, l2, l3;

    always @(*) begin
        fc1_lane_sum = 32'sd0;
        for (l1 = 0; l1 < LANES; l1 = l1 + 1)
            if (mac_idx * LANES + l1 < FEAT_NUM)
                fc1_lane_sum = fc1_lane_sum
                    + $signed(feat[mac_idx * LANES + l1])
                    * $signed(fc1_w[row_idx * FEAT_NUM + mac_idx * LANES + l1]);
    end

    always @(*) begin
        fc2_lane_sum = 32'sd0;
        for (l2 = 0; l2 < LANES; l2 = l2 + 1)
            if (mac_idx * LANES + l2 < HIDDEN)
                fc2_lane_sum = fc2_lane_sum
                    + $signed(hidden[mac_idx * LANES + l2])
                    * $signed(fc2_w[row_idx * HIDDEN + mac_idx * LANES + l2]);
    end

    always @(*) begin
        gate_lane_sum = 32'sd0;
        for (l3 = 0; l3 < LANES; l3 = l3 + 1)
            if (mac_idx * LANES + l3 < FEAT_NUM)
                gate_lane_sum = gate_lane_sum
                    + $signed(feat[mac_idx * LANES + l3])
                    * $signed(gate_w[mac_idx * LANES + l3]);
    end

    wire signed [31:0] fc1_step_acc = acc + fc1_lane_sum;
    wire signed [31:0] fc2_step_acc = acc + fc2_lane_sum;
    wire signed [31:0] gate_step_acc = acc + gate_lane_sum;
    wire signed [7:0] gate_pre_combo = requant8(PIPE ? gate_step_acc : gate_acc_hold, mg, ng);
    wire [15:0] gate_lut_combo = sigmoid_lut[{~gate_pre_combo[7], gate_pre_combo[6:0]}];
    wire signed [7:0] delta0 = tanh_lut[{~zq[0][7], zq[0][6:0]}];
    wire signed [7:0] delta1 = tanh_lut[{~zq[1][7], zq[1][6:0]}];
    wire signed [7:0] delta2 = tanh_lut[{~zq[2][7], zq[2][6:0]}];

    always @(posedge CLK or posedge RST) begin
        if (RST) begin
            state <= S_IDLE;
            DONE <= 0;
            mac_idx <= 0;
            row_idx <= 0;
            acc <= 0;
            gate_acc_hold <= 0;
            gate_pre <= 0;
            GATE_Q16 <= 0;
            LLR_OUT <= 0;
        end else begin
            DONE <= 0;
            case (state)
                S_IDLE: begin
                    if (START) begin
                        if (PIPE) begin
                            for (i = 0; i < FEAT_NUM; i = i + 1)
                                feat[i] <= FEAT_IN[i * 8 +: 8];
                            row_idx <= 0;
                            mac_idx <= 0;
                            acc <= fc1_b[0];
                            state <= S_FC1;
                        end else
                            state <= S_LOAD;
                    end
                end
                S_LOAD: begin
                    for (i = 0; i < FEAT_NUM; i = i + 1)
                        feat[i] <= FEAT_IN[i * 8 +: 8];
                    row_idx <= 0;
                    mac_idx <= 0;
                    acc <= fc1_b[0];
                    state <= S_FC1;
                end
                S_FC1: begin
                    acc <= fc1_step_acc;
                    if (mac_idx == FC1_STEPS - 1) begin
                        hidden[row_idx] <= relu8(requant8(fc1_step_acc, m1, n1));
                        mac_idx <= 0;
                        if (row_idx == HIDDEN - 1) begin
                            row_idx <= 0;
                            acc <= fc2_b[0];
                            state <= S_FC2;
                        end else begin
                            row_idx <= row_idx + 1;
                            acc <= fc1_b[row_idx + 1];
                        end
                    end else
                        mac_idx <= mac_idx + 1;
                end
                S_FC2: begin
                    acc <= fc2_step_acc;
                    if (mac_idx == FC2_STEPS - 1) begin
                        zq[row_idx] <= requant8(fc2_step_acc, m2, n2);
                        mac_idx <= 0;
                        if (row_idx == OUT_NUM - 1) begin
                            row_idx <= 0;
                            acc <= gate_b[0];
                            state <= S_GATE;
                        end else begin
                            row_idx <= row_idx + 1;
                            acc <= fc2_b[row_idx + 1];
                        end
                    end else
                        mac_idx <= mac_idx + 1;
                end
                S_GATE: begin
                    acc <= gate_step_acc;
                    if (mac_idx == GATE_STEPS - 1) begin
                        if (PIPE) begin
                            GATE_Q16 <= gate_lut_combo;
                            LLR_OUT[0 * 8 +: 8] <= apply_residual(LLR_ANCHOR[0 * 8 +: 8], delta0, gate_lut_combo);
                            LLR_OUT[1 * 8 +: 8] <= apply_residual(LLR_ANCHOR[1 * 8 +: 8], delta1, gate_lut_combo);
                            LLR_OUT[2 * 8 +: 8] <= apply_residual(LLR_ANCHOR[2 * 8 +: 8], delta2, gate_lut_combo);
                            DONE <= 1;
                            for (i = 0; i < FEAT_NUM; i = i + 1)
                                feat[i] <= FEAT_IN[i * 8 +: 8];
                            row_idx <= 0;
                            mac_idx <= 0;
                            acc <= fc1_b[0];
                            state <= S_FC1;
                        end else begin
                            gate_acc_hold <= gate_step_acc;
                            state <= S_GATE_APPLY;
                        end
                    end else
                        mac_idx <= mac_idx + 1;
                end
                S_GATE_APPLY: begin
                    gate_pre <= gate_pre_combo;
                    GATE_Q16 <= gate_lut_combo;
                    state <= S_OUT;
                end
                S_OUT: begin
                    LLR_OUT[0 * 8 +: 8] <= apply_residual(LLR_ANCHOR[0 * 8 +: 8], delta0, GATE_Q16);
                    LLR_OUT[1 * 8 +: 8] <= apply_residual(LLR_ANCHOR[1 * 8 +: 8], delta1, GATE_Q16);
                    LLR_OUT[2 * 8 +: 8] <= apply_residual(LLR_ANCHOR[2 * 8 +: 8], delta2, GATE_Q16);
                    DONE <= 1;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

// Symbol-level three-stage pipeline: FC1 -> FC2 -> gate.
// Same arithmetic as GEMV_MLP_CORE, so every output is bit-identical to the
// sequential reference; only the schedule changes.
//
//   stage 1 FC1  : ROWS_PER_CYCLE hidden rows per cycle, each row a fully
//                  parallel FEAT_NUM-input dot product plus bias, requantised
//                  and rectified
//   stage 2 FC2  : OUT_NUM output rows per cycle, requantised to z
//   stage 3 GATE : FEAT_NUM-input dot product, requantised, sigmoid look-up,
//                  then LLR_OUT = sat8(anchor + gate * tanh_lut[z])
module GEMV_MLP_PIPE #(
    parameter ROWS_PER_CYCLE = 15,
    parameter FEAT_NUM = 13,
    parameter HIDDEN = 24,
    parameter OUT_NUM = 3,
    parameter WEIGHT_DIR = "pim_predecoder/rtl/Weights"
) (
    input  wire               CLK,
    input  wire               RST,
    input  wire               START,
    input  wire signed [FEAT_NUM * 8 - 1:0] FEAT_IN,
    input  wire signed [OUT_NUM * 8 - 1:0]  LLR_ANCHOR,
    output reg                DONE,
    output reg  signed [OUT_NUM * 8 - 1:0]  LLR_OUT,
    output reg  [15:0]        GATE_Q16
);
    localparam FC1_CYCLES = (HIDDEN + ROWS_PER_CYCLE - 1) / ROWS_PER_CYCLE;

    reg signed [7:0]  fc1_w [0:HIDDEN * FEAT_NUM - 1];
    reg signed [31:0] fc1_b [0:HIDDEN - 1];
    reg signed [7:0]  fc2_w [0:OUT_NUM * HIDDEN - 1];
    reg signed [31:0] fc2_b [0:OUT_NUM - 1];
    reg signed [7:0]  gate_w [0:FEAT_NUM - 1];
    reg signed [31:0] gate_b [0:0];
    reg        [31:0] rq [0:5];
    reg signed [7:0]  tanh_lut [0:255];
    reg        [15:0] sigmoid_lut [0:255];

    initial begin
        $readmemh({WEIGHT_DIR, "/fc1_w.hex"}, fc1_w);
        $readmemh({WEIGHT_DIR, "/fc1_b.hex"}, fc1_b);
        $readmemh({WEIGHT_DIR, "/fc2_w.hex"}, fc2_w);
        $readmemh({WEIGHT_DIR, "/fc2_b.hex"}, fc2_b);
        $readmemh({WEIGHT_DIR, "/gate_w.hex"}, gate_w);
        $readmemh({WEIGHT_DIR, "/gate_b.hex"}, gate_b);
        $readmemh({WEIGHT_DIR, "/requant.hex"}, rq);
        $readmemh({WEIGHT_DIR, "/tanh_lut.hex"}, tanh_lut);
        $readmemh({WEIGHT_DIR, "/sigmoid_lut.hex"}, sigmoid_lut);
    end

    wire [15:0] m1 = rq[0][15:0];
    wire [5:0]  n1 = rq[1][5:0];
    wire [15:0] m2 = rq[2][15:0];
    wire [5:0]  n2 = rq[3][5:0];
    wire [15:0] mg = rq[4][15:0];
    wire [5:0]  ng = rq[5][5:0];

    reg       running;
    reg [7:0] pos;
    reg       v_fc2;
    reg       v_gate;

    wire s1_last  = running && (pos == FC1_CYCLES - 1);
    wire fc2_fire = running && (pos == 0) && v_fc2;
    wire gate_fire = running && v_gate;

    // Stage 1
    reg signed [31:0] fc1_sum [0:ROWS_PER_CYCLE - 1];
    reg [7:0]         row_of  [0:ROWS_PER_CYCLE - 1];
    integer r, k, o, h;

    always @(*) begin
        for (r = 0; r < ROWS_PER_CYCLE; r = r + 1) begin
            if (pos * ROWS_PER_CYCLE + r < HIDDEN)
                row_of[r] = pos * ROWS_PER_CYCLE + r;
            else
                row_of[r] = 0;
            fc1_sum[r] = fc1_b[row_of[r]];
            for (k = 0; k < FEAT_NUM; k = k + 1)
                fc1_sum[r] = fc1_sum[r]
                    + $signed(FEAT_IN[k * 8 +: 8])
                    * $signed(fc1_w[row_of[r] * FEAT_NUM + k]);
        end
    end

    // Stage 2
    reg signed [7:0] hidden [0:HIDDEN - 1];
    reg signed [7:0] zq [0:OUT_NUM - 1];
    reg signed [31:0] fc2_sum [0:OUT_NUM - 1];

    always @(*) begin
        for (o = 0; o < OUT_NUM; o = o + 1) begin
            fc2_sum[o] = fc2_b[o];
            for (h = 0; h < HIDDEN; h = h + 1)
                fc2_sum[o] = fc2_sum[o]
                    + $signed(hidden[h]) * $signed(fc2_w[o * HIDDEN + h]);
        end
    end

    // Stage 3
    reg signed [7:0] feat_s2 [0:FEAT_NUM - 1];
    reg signed [7:0] feat_s3 [0:FEAT_NUM - 1];
    reg signed [OUT_NUM * 8 - 1:0] anchor_s2;
    reg signed [OUT_NUM * 8 - 1:0] anchor_s3;

    reg signed [31:0] gate_sum;
    always @(*) begin
        gate_sum = gate_b[0];
        for (k = 0; k < FEAT_NUM; k = k + 1)
            gate_sum = gate_sum + $signed(feat_s3[k]) * $signed(gate_w[k]);
    end
    wire signed [7:0] g_pre = requant8(gate_sum, mg, ng);
    wire [15:0] gate_lut = sigmoid_lut[{~g_pre[7], g_pre[6:0]}];
    wire signed [7:0] delta0 = tanh_lut[{~zq[0][7], zq[0][6:0]}];
    wire signed [7:0] delta1 = tanh_lut[{~zq[1][7], zq[1][6:0]}];
    wire signed [7:0] delta2 = tanh_lut[{~zq[2][7], zq[2][6:0]}];

    always @(posedge CLK or posedge RST) begin
        if (RST) begin
            running <= 0;
            pos <= 0;
            v_fc2 <= 0;
            v_gate <= 0;
            DONE <= 0;
            GATE_Q16 <= 0;
            LLR_OUT <= 0;
        end else begin
            DONE <= 0;

            if (gate_fire) begin
                GATE_Q16 <= gate_lut;
                LLR_OUT[0 * 8 +: 8] <= apply_residual(anchor_s3[0 * 8 +: 8], delta0, gate_lut);
                LLR_OUT[1 * 8 +: 8] <= apply_residual(anchor_s3[1 * 8 +: 8], delta1, gate_lut);
                LLR_OUT[2 * 8 +: 8] <= apply_residual(anchor_s3[2 * 8 +: 8], delta2, gate_lut);
                DONE <= 1;
            end

            if (fc2_fire) begin
                for (o = 0; o < OUT_NUM; o = o + 1)
                    zq[o] <= requant8(fc2_sum[o], m2, n2);
                for (k = 0; k < FEAT_NUM; k = k + 1)
                    feat_s3[k] <= feat_s2[k];
                anchor_s3 <= anchor_s2;
            end

            if (running)
                for (r = 0; r < ROWS_PER_CYCLE; r = r + 1)
                    if (pos * ROWS_PER_CYCLE + r < HIDDEN)
                        hidden[pos * ROWS_PER_CYCLE + r] <= relu8(requant8(fc1_sum[r], m1, n1));
            if (s1_last) begin
                for (k = 0; k < FEAT_NUM; k = k + 1)
                    feat_s2[k] <= FEAT_IN[k * 8 +: 8];
                anchor_s2 <= LLR_ANCHOR;
            end

            if (fc2_fire)
                v_fc2 <= 0;
            if (s1_last)
                v_fc2 <= 1;
            if (gate_fire)
                v_gate <= 0;
            if (fc2_fire)
                v_gate <= 1;

            if (!running) begin
                if (START) begin
                    running <= 1;
                    pos <= 0;
                end
            end else
                pos <= (pos == FC1_CYCLES - 1) ? 0 : pos + 1;
        end
    end
endmodule
