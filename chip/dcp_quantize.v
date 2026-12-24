// Integer quantizer (DCP-SPEC-0.1 8.4): I/Q accumulator -> 6-bit symbol.
// Amplitude by squared magnitude against (128, 384, 640) << gain_shift.
// Phase is the nearest of 16 phases by integer dot product; exactly on
// a phase boundary it rounds toward the increasing phase number,
// including the 15 -> 0 wrap.  No atan2, no square root.
`timescale 1ns / 1ps

module dcp_quantize (
    input  wire signed [23:0] acc_i,
    input  wire signed [23:0] acc_q,
    input  wire [2:0]         gain_shift,
    output reg  [5:0]         symbol
);
    // Saturate to the reference accumulator limit before quantizing.
    wire signed [23:0] sat_i = acc_i;
    wire signed [23:0] sat_q = acc_q;

    wire [47:0] mag_sq = sat_i * sat_i + sat_q * sat_q;

    wire [17:0] thr0 = 18'd128 << gain_shift;
    wire [17:0] thr1 = 18'd384 << gain_shift;
    wire [17:0] thr2 = 18'd640 << gain_shift;

    reg [1:0] amplitude;
    always @* begin
        if (mag_sq < thr0 * thr0)
            amplitude = 2'd0;
        else if (mag_sq < thr1 * thr1)
            amplitude = 2'd1;
        else if (mag_sq < thr2 * thr2)
            amplitude = 2'd2;
        else
            amplitude = 2'd3;
    end

    // Dots with the 16 unit vectors; dot[k+8] = -dot[k].
    wire signed [32:0] dot0 = 256 * sat_i;
    wire signed [32:0] dot1 = 237 * sat_i + 98 * sat_q;
    wire signed [32:0] dot2 = 181 * (sat_i + sat_q);
    wire signed [32:0] dot3 = 98 * sat_i + 237 * sat_q;
    wire signed [32:0] dot4 = 256 * sat_q;
    wire signed [32:0] dot5 = -98 * sat_i + 237 * sat_q;
    wire signed [32:0] dot6 = 181 * (sat_q - sat_i);
    wire signed [32:0] dot7 = -237 * sat_i + 98 * sat_q;

    reg signed [32:0] dots [0:15];
    reg signed [32:0] best;
    reg [3:0] phase;
    integer k;

    always @* begin
        dots[0] = dot0;   dots[1] = dot1;   dots[2] = dot2;   dots[3] = dot3;
        dots[4] = dot4;   dots[5] = dot5;   dots[6] = dot6;   dots[7] = dot7;
        dots[8] = -dot0;  dots[9] = -dot1;  dots[10] = -dot2; dots[11] = -dot3;
        dots[12] = -dot4; dots[13] = -dot5; dots[14] = -dot6; dots[15] = -dot7;
        best = dots[0];
        phase = 4'd0;
        // >= keeps the largest tied phase (boundary rounds upward).
        for (k = 1; k < 16; k = k + 1) begin
            if (dots[k] >= best) begin
                best = dots[k];
                phase = k[3:0];
            end
        end
        if (dots[0] == best && dots[15] == best)
            phase = 4'd0;  // 15 -> 0 wrap
        symbol = (amplitude == 2'd0) ? 6'd0 : {phase, amplitude};
    end
endmodule
