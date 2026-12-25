# make                    -> hil_pc (needs ../../balancer_sim/export from export_policy.py)
# make EXPORT=/some/dir   -> use another export folder
# make NOPOLICY=1         -> PID-only build, no export needed
EXPORT ?= ../../balancer_sim/export
CFLAGS ?= -O2 -Wall -Wextra -I../Core/Inc
SRC = hil_pc_main.c ../Core/Src/hil_core.c

ifeq ($(NOPOLICY),1)
CFLAGS += -DHIL_ENABLE_POLICY=0
else
CFLAGS += -I$(EXPORT)
SRC += $(EXPORT)/policy_infer.c
endif

hil_pc: $(SRC)
	$(CC) $(CFLAGS) -o $@ $(SRC) -lm
clean:
	rm -f hil_pc
