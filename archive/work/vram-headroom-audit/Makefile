# hipalloc-trace -- LD_PRELOAD interposer that names the caller of every HIP allocation.
#
# Not part of the delivery.  Build:  make  ->  hipalloc-trace.so
CC      ?= gcc
CFLAGS  ?= -O2 -g -fPIC -Wall -Wextra -Wno-unused-parameter
LDFLAGS ?= -shared -ldl -lpthread

all: hipalloc-trace.so

hipalloc-trace.so: hipalloc-trace.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f hipalloc-trace.so

.PHONY: all clean
