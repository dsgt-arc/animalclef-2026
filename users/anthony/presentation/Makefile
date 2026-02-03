# Mount the user workspace root so ../experiments/ relative paths resolve
USER_ROOT := $(shell cd .. && pwd)
export XDG_RUNTIME_DIR ?= /tmp/runtime-$(shell id -u)
PANDOC = mkdir -p $(XDG_RUNTIME_DIR) && podman run --rm -v $(USER_ROOT):/workspace -w /workspace/presentation docker.io/pandoc/extra

all: 2026-02-01-progress.pdf

%.pdf: %.md
	$(PANDOC) $< -t beamer -o $(@:.pdf=-uncompressed.pdf)
	gs -sDEVICE=pdfwrite -dCompatibilityLevel=1.4 -dPDFSETTINGS=/ebook \
		-dNOPAUSE -dBATCH -dQUIET -sOutputFile=$@ $(@:.pdf=-uncompressed.pdf)
	rm -f $(@:.pdf=-uncompressed.pdf)

clean:
	rm -f *.pdf
