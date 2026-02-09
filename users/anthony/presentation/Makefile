# Build Beamer presentations from Markdown via Pandoc in Podman.
#
# On PACE, set XDG_RUNTIME_DIR before running:
#   export XDG_RUNTIME_DIR=/tmp/runtime-$(id -u) && mkdir -p "$XDG_RUNTIME_DIR"
#   make

# Mount the user workspace root so ../experiments/ relative paths resolve
USER_ROOT := $(shell cd .. && pwd)

SOURCES := $(wildcard *.md)
PDFS := $(SOURCES:.md=.pdf)

XDG_RUNTIME_DIR ?= /tmp/runtime-$(shell id -u)
export XDG_RUNTIME_DIR

PANDOC = mkdir -p $(XDG_RUNTIME_DIR) && podman run --rm \
	-v $(USER_ROOT):/workspace \
	-w /workspace/presentation \
	docker.io/pandoc/extra:latest

.PHONY: all clean

all: $(PDFS)

%.pdf: %.md
	$(PANDOC) $< -t beamer --pdf-engine=xelatex -o $(@:.pdf=-uncompressed.pdf)
	gs -sDEVICE=pdfwrite -dCompatibilityLevel=1.4 -dPDFSETTINGS=/ebook \
		-dNOPAUSE -dBATCH -dQUIET -sOutputFile=$@ $(@:.pdf=-uncompressed.pdf)
	rm -f $(@:.pdf=-uncompressed.pdf)

clean:
	rm -f $(PDFS)
