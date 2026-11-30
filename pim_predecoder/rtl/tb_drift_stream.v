// Drive DRIFT_DETECTOR_CODEWORD with an arbitrary cycle-row stream read from
// a hex file and print the Q16 score it publishes at BATCH_END.
//
// Used by tests/test_cosim.py::test_drift_score_python_rtl_permutations to
// check that the RTL score equals the Python Eq. (7) score on the natural
// cycle order and on every permutation of the cycles, so that the statistic
// the thresholds are calibrated on is the statistic the hardware gates on.
//
//   iverilog -P tb_drift_stream.N_BITS=<w> -P tb_drift_stream.N_ROWS=<T> \
//            -P tb_drift_stream.N_CW=<codewords> ...
//   +rows=<file>   hex file, one N_BITS-wide row per line, N_CW*N_ROWS lines
//
// Prints one line "SCORE <cw> <q16>" per codeword.
`timescale 1ns/1ps

module tb_drift_stream;
    parameter integer N_BITS = 16;
    parameter integer N_ROWS = 4;
    parameter integer N_CW = 1;

    reg clk = 0, rst = 1, cycle_row_last = 0, batch_end = 0;
    reg [N_BITS-1:0] cur_bits = 0;
    wire [15:0] score;
    reg [N_BITS-1:0] rows [0:N_CW*N_ROWS-1];
    // 512 bytes: a truncated +rows path would silently leave `rows` at zero.
    reg [8*512-1:0] path;
    integer cw, r;

    always #5 clk = ~clk;

    DRIFT_DETECTOR_CODEWORD #(.N_BITS(N_BITS)) dut (
        .CLK(clk), .RST(rst), .CYCLE_ROW_LAST(cycle_row_last),
        .CUR_BITS(cur_bits), .BATCH_END(batch_end), .DRIFT_SCORE_Q16(score));

    initial begin
        if (!$value$plusargs("rows=%s", path)) begin
            $display("FAIL: +rows=<file> missing");
            $finish;
        end
        $readmemh(path, rows);

        @(negedge clk); @(negedge clk);
        rst = 0;
        for (cw = 0; cw < N_CW; cw = cw + 1) begin
            // Stimulus changes on the falling edge so that it never races the
            // DUT's own prev_bits <= CUR_BITS update on the rising edge.
            for (r = 0; r < N_ROWS; r = r + 1) begin
                @(negedge clk);
                cur_bits = rows[cw*N_ROWS + r];
                cycle_row_last = 1;
                batch_end = (r == N_ROWS - 1);
                @(posedge clk);
            end
            @(negedge clk);
            cycle_row_last = 0;
            batch_end = 0;
            @(posedge clk);
            $display("SCORE %0d %0d", cw, score);
        end
        $finish;
    end
endmodule
