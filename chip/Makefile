# Requires Icarus Verilog (iverilog/vvp). Not available in every
# environment; gen_vectors.py needs only Python + the reference model.
IVERILOG ?= iverilog
VVP ?= vvp

RTL = dcp_contrib.v dcp_quantize.v dcp_unit.v

.PHONY: test vectors clean
test: tb_dcp_unit.vvp
	$(VVP) tb_dcp_unit.vvp

tb_dcp_unit.vvp: $(RTL) tb_dcp_unit.v
	$(IVERILOG) -g2005 -Wall -o $@ $(RTL) tb_dcp_unit.v

vectors:
	python3 gen_vectors.py

clean:
	rm -f tb_dcp_unit.vvp
