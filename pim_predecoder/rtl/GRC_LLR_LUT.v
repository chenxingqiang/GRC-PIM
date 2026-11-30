// Hardware-aligned LLR LUT — matches deps/NBLDPC_PIM/NBLDPC_Verilog/LLR_TRANS.v
module GRC_MESSAGE_TRANS #(
    parameter INPUT_BIT = 3,
    parameter LLR_BIT = 3,
    parameter FIELD = 3
) (
    input  wire [INPUT_BIT - 1:0] INPUT,
    input  wire                   CIM_E,
    output wire [FIELD * LLR_BIT - 1:0] OUTPUT_LLR
);
    reg signed [FIELD - 1:0][LLR_BIT - 1:0] OUTPUT_LLR_LOC;
    generate
        genvar i, j;
        for (i = 0; i < FIELD; i = i + 1) begin
            for (j = 0; j < LLR_BIT; j = j + 1) begin
                assign OUTPUT_LLR[i * LLR_BIT + j] = OUTPUT_LLR_LOC[i][j];
            end
        end
    endgenerate
    always @(*) begin
        case (INPUT)
            3'b000: begin
                OUTPUT_LLR_LOC[0] <= 3'sb010;
                OUTPUT_LLR_LOC[1] <= 3'sb001;
                OUTPUT_LLR_LOC[2] <= 3'sb000;
            end
            3'b001: begin
                OUTPUT_LLR_LOC[0] <= 3'sb001;
                OUTPUT_LLR_LOC[1] <= 3'sb010;
                if (CIM_E == 0)
                    OUTPUT_LLR_LOC[2] <= 3'sb000;
                else
                    OUTPUT_LLR_LOC[2] <= 3'sb001;
            end
            3'b010: begin
                OUTPUT_LLR_LOC[0] <= 3'sb001;
                OUTPUT_LLR_LOC[1] <= 3'sb001;
                OUTPUT_LLR_LOC[2] <= 3'sb010;
            end
            3'b011: begin
                OUTPUT_LLR_LOC[0] <= 3'sb010;
                OUTPUT_LLR_LOC[1] <= 3'sb001;
                OUTPUT_LLR_LOC[2] <= 3'sb001;
            end
            3'b100: begin
                OUTPUT_LLR_LOC[0] <= 3'sb001;
                OUTPUT_LLR_LOC[1] <= 3'sb010;
                OUTPUT_LLR_LOC[2] <= 3'sb000;
            end
            default: begin
                OUTPUT_LLR_LOC[0] <= 3'sb000;
                OUTPUT_LLR_LOC[1] <= 3'sb000;
                OUTPUT_LLR_LOC[2] <= 3'sb000;
            end
        endcase
    end
endmodule

// Per-read log-likelihood of the three GF(3) candidates from one 2-bit read.
//
// Bit-exact with pim_predecoder/hw/fixed_point.anchor_int: each candidate lane
// receives -dist * PENALTY, where dist is the Hamming distance between the read
// pair (HI, LO) and the candidate's pair (0,0), (0,1), (1,0), and PENALTY is
// round(ANCHOR_SCALE * log((1-p)/p)) for the operating point (11 at p = 5e-3,
// ANCHOR_SCALE = 2). HI is the symbol's first stored bit, LO its second; the
// illegal read 11 is one unit away from candidates 1 and 2 and two from 0.
// Four reads are summed in a 12-bit lane, so PENALTY may be up to 255.
module LLR_READ_LUT #(
    parameter LANE_BIT = 10
) (
    input  wire       HI,
    input  wire       LO,
    input  wire [7:0] PENALTY,
    output wire signed [3 * LANE_BIT - 1:0] LANES
);
    wire [1:0] d0 = {1'b0, HI} + {1'b0, LO};
    wire [1:0] d1 = {1'b0, HI} + {1'b0, ~LO};
    wire [1:0] d2 = {1'b0, ~HI} + {1'b0, LO};
    wire [LANE_BIT - 1:0] p0 = {{(LANE_BIT - 2){1'b0}}, d0} * {{(LANE_BIT - 8){1'b0}}, PENALTY};
    wire [LANE_BIT - 1:0] p1 = {{(LANE_BIT - 2){1'b0}}, d1} * {{(LANE_BIT - 8){1'b0}}, PENALTY};
    wire [LANE_BIT - 1:0] p2 = {{(LANE_BIT - 2){1'b0}}, d2} * {{(LANE_BIT - 8){1'b0}}, PENALTY};
    wire signed [LANE_BIT - 1:0] l0 = -$signed(p0);
    wire signed [LANE_BIT - 1:0] l1 = -$signed(p1);
    wire signed [LANE_BIT - 1:0] l2 = -$signed(p2);
    assign LANES = {l2, l1, l0};
endmodule

// Accumulate T-cycle integer LLRs per symbol (B' product in hardware domain).
module B_PRIME_ACCUM #(
    parameter FIELD = 3,
    parameter LLR_BIT = 3,
    parameter ACCUM_BIT = 8
) (
    input  wire signed [FIELD * LLR_BIT - 1:0] CYCLE_LLR,
    input  wire                                ACCUM_RST,
    input  wire                                ACCUM_EN,
    output reg  signed [FIELD * ACCUM_BIT - 1:0] ACCUM_LLR
);
    integer k;
    wire signed [LLR_BIT - 1:0] c0, c1, c2;
    wire signed [ACCUM_BIT - 1:0] a0, a1, a2;
    assign c0 = CYCLE_LLR[0 * LLR_BIT +: LLR_BIT];
    assign c1 = CYCLE_LLR[1 * LLR_BIT +: LLR_BIT];
    assign c2 = CYCLE_LLR[2 * LLR_BIT +: LLR_BIT];
    assign a0 = ACCUM_LLR[0 * ACCUM_BIT +: ACCUM_BIT];
    assign a1 = ACCUM_LLR[1 * ACCUM_BIT +: ACCUM_BIT];
    assign a2 = ACCUM_LLR[2 * ACCUM_BIT +: ACCUM_BIT];
    always @(posedge ACCUM_EN or posedge ACCUM_RST) begin
        if (ACCUM_RST) begin
            ACCUM_LLR <= 0;
        end else if (ACCUM_EN) begin
            ACCUM_LLR[0 * ACCUM_BIT +: ACCUM_BIT] <= a0 + {{(ACCUM_BIT-LLR_BIT){c0[LLR_BIT-1]}}, c0};
            ACCUM_LLR[1 * ACCUM_BIT +: ACCUM_BIT] <= a1 + {{(ACCUM_BIT-LLR_BIT){c1[LLR_BIT-1]}}, c1};
            ACCUM_LLR[2 * ACCUM_BIT +: ACCUM_BIT] <= a2 + {{(ACCUM_BIT-LLR_BIT){c2[LLR_BIT-1]}}, c2};
        end
    end
endmodule
