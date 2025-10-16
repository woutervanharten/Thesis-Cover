FROM wvharten/dolfinx:openmpi-onbuild

ENV PKG_CONFIG_PATH=/usr/local/dolfinx-complex/lib/pkgconfig:$PKG_CONFIG_PATH \
    PETSC_ARCH=linux-gnu-complex128-32 \
    PYTHONPATH=/usr/local/dolfinx-complex/lib/python3.12/dist-packages:$PYTHONPATH \
    LD_LIBRARY_PATH=/usr/local/dolfinx-complex/lib:$LD_LIBRARY_PATH \
    HWLOC_HIDE_ERRORS=2

RUN pip3 install structlog meshio

RUN pip3 install urwid==2.0.1


ENTRYPOINT [ "/bin/bash" ]
