// Contribution of one connection: symbol rotated by the weight phase,
// scaled by symbol_amplitude * weight_amplitude (DCP-SPEC-0.1 8.3).
// Table lookup + small multiply only; no floating point.
//
// symbol: {phase[3:0], amplitude[1:0]}
// weight: {delay, amplitude[2:0], phase[3:0]}  (delay handled by caller)
`timescale 1ns / 1ps

module dcp_contrib (
    input  wire [5:0]        symbol,
    input  wire [7:0]        weight,
    output reg  signed [15:0] contrib_i,
    output reg  signed [15:0] contrib_q
);
    wire [3:0] rotated_phase = symbol[5:2] + weight[3:0];
    wire [5:0] magnitude = symbol[1:0] * weight[6:4];  // max 3*7 = 21

    reg signed [9:0] unit_i;
    reg signed [9:0] unit_q;

    // Unit vectors, magnitude 256 (SPEC appendix A).
    always @* begin
        case (rotated_phase)
            4'd0:  begin unit_i =  256; unit_q =    0; end
            4'd1:  begin unit_i =  237; unit_q =   98; end
            4'd2:  begin unit_i =  181; unit_q =  181; end
            4'd3:  begin unit_i =   98; unit_q =  237; end
            4'd4:  begin unit_i =    0; unit_q =  256; end
            4'd5:  begin unit_i =  -98; unit_q =  237; end
            4'd6:  begin unit_i = -181; unit_q =  181; end
            4'd7:  begin unit_i = -237; unit_q =   98; end
            4'd8:  begin unit_i = -256; unit_q =    0; end
            4'd9:  begin unit_i = -237; unit_q =  -98; end
            4'd10: begin unit_i = -181; unit_q = -181; end
            4'd11: begin unit_i =  -98; unit_q = -237; end
            4'd12: begin unit_i =    0; unit_q = -256; end
            4'd13: begin unit_i =   98; unit_q = -237; end
            4'd14: begin unit_i =  181; unit_q = -181; end
            default: begin unit_i = 237; unit_q =  -98; end  // phase 15
        endcase
    end

    always @* begin
        contrib_i = unit_i * $signed({1'b0, magnitude});
        contrib_q = unit_q * $signed({1'b0, magnitude});
    end
endmodule
