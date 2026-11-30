// Convert a GRC int8 LLR lane (1/ANCHOR_SCALE nat) to the ECC decoder's 3-bit
// signed prior: arithmetic shift by SHIFT (SHIFT = 1 turns 1/2-nat units into
// 1-nat units), then saturate to [-4, 3]. Matches hw.llr.int8_to_llr3.

function automatic signed [2:0] sat_llr3;
    input signed [7:0] v;
    input integer shift;
    reg signed [7:0] s;
    begin
        s = v >>> shift;
        if (s > 3)
            sat_llr3 = 3'sd3;
        else if (s < -4)
            sat_llr3 = -3'sd4;
        else
            sat_llr3 = s[2:0];
    end
endfunction

module LLR_I8_VEC_TO_ECC9 #(
    parameter SHIFT = 1
) (
    input  wire signed [23:0] LLR_I8,
    output wire signed [8:0]  LLR_ECC9
);
    wire signed [7:0] c0 = LLR_I8[7:0];
    wire signed [7:0] c1 = LLR_I8[15:8];
    wire signed [7:0] c2 = LLR_I8[23:16];
    assign LLR_ECC9 = {sat_llr3(c2, SHIFT), sat_llr3(c1, SHIFT), sat_llr3(c0, SHIFT)};
endmodule
