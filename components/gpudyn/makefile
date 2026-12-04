SRCSF = src/gpu_device.F90 src/gpu_swapsmooth.F90 src/gpu_pointwise.F90 src/gpu_halo.F90 src/gpu_physics.F90 src/gpu_misc.F90 src/gpu_lowerbc.F90 src/gpu_smagorinsky.F90 src/gpu_viscdiff.F90 src/gpu_pwadvection.F90 src/gpu_ultimateflux.F90 src/gpu_tvdflux.F90 src/gpu_tvdadvection.F90 src/gpu_fft.F90 src/snapshot.F90 src/gpudyn.F90

BUILDDIR=build
COREDIR=../../model_core/build
FFLAGS=-I $(BUILDDIR) -I $(COREDIR) $(COMPILERFFLAGS)
OBJS = $(patsubst %.F90,$(BUILDDIR)/%.o,$(SRCSF))

all: create-build-dirs $(OBJS)

create-build-dirs:
	mkdir -p $(BUILDDIR)

$(OBJS) : $(BUILDDIR)/%.o : %.F90
	$(FTN) $(OPT) $(FFLAGS) $< -o $(BUILDDIR)/$(notdir $@)
