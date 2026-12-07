# make all        -> build+run everything (tools/run_all.sh)
# make run F=004  -> only paths containing "004"
# make setup      -> python venv + CUTLASS headers
all: ; tools/run_all.sh
run: ; tools/run_all.sh $(F)
setup: ; tools/setup.sh
serve: ; python3 -m http.server 8000
clean: ; rm -rf results/bin results/logs
.PHONY: all run setup serve clean
