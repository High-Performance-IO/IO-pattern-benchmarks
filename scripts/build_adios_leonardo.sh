#!/bin/bash
# Builds ADIOS2 2.10.2 (SST over UCX) and the programs of this repository on Leonardo, under ADIOS_WORK
# (default $CINECA_SCRATCH/clip/adios2): ADIOS2 in install/, the programs in prog/.
# Put the release tarball at $CINECA_SCRATCH/adios2-2.10.2.tar.gz first
# (https://github.com/ornladios/ADIOS2/archive/refs/tags/v2.10.2.tar.gz, sha256
# 14cf0bcd94772194bce0f2c0e74dba187965d1cffd12d45f801c32929158579e).
set -eo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd)   # this repository
source /etc/profile 2>/dev/null || true
module purge; module load gcc/12.2.0 hpcx-mpi/2.19
export CC=gcc CXX=g++
HPCX_UCX=/leonardo/prod/spack/06/install/0.22/linux-rhel8-icelake/gcc-8.5.0/nvhpc-24.5-torlmnyzcexnrs6pq4cccabv7ehkv3xy/Linux_x86_64/24.5/comm_libs/12.4/hpcx/hpcx-2.19/ucx/mt
export LD_LIBRARY_PATH=$HPCX_UCX/lib:$LD_LIBRARY_PATH
A=${ADIOS_WORK:-$CINECA_SCRATCH/clip/adios2}; mkdir -p $A; cd $A
# HPC-X's UCX CMake package points at the machine it was built on: use a copy with our paths
rm -rf ucx-cmake; cp -r $HPCX_UCX/lib/cmake/ucx ucx-cmake
sed -i "s|/build-result/hpcx-v2.19-gcc-mlnx_ofed-redhat7-cuda12-x86_64/ucx/mt|$HPCX_UCX|g" ucx-cmake/*.cmake
[[ -f install/lib64/cmake/adios2/adios2-config.cmake ]] || rm -rf build
[[ -d ADIOS2-2.10.2 ]] || tar xzf $CINECA_SCRATCH/adios2-2.10.2.tar.gz
if [[ ! -d install ]]; then
cmake -S ADIOS2-2.10.2 -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include cstdint" \
  -DADIOS2_USE_MPI=OFF -DADIOS2_USE_Fortran=OFF -DADIOS2_USE_Python=OFF -DADIOS2_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
  -DADIOS2_USE_HDF5=OFF -DADIOS2_USE_ZeroMQ=OFF -DADIOS2_USE_SST=ON -DADIOS2_USE_UCX=ON -Ducx_DIR=$A/ucx-cmake -DUCX_DIR=$A/ucx-cmake \
  -DADIOS2_USE_DataMan=OFF -DCMAKE_INSTALL_PREFIX=$A/install > cmake.log 2>&1
grep -iE "UCX|SST|libfabric|RDMA" cmake.log | head -20
cmake --build build -j8 > build.log 2>&1 || { grep -m10 error build.log; exit 1; }
cmake --install build > install.log 2>&1
fi
# a build folder configured for another checkout cannot be reused
grep -qx "CMAKE_HOME_DIRECTORY:INTERNAL=$SRC" $A/prog/CMakeCache.txt 2>/dev/null || rm -rf $A/prog
cmake -S $SRC -B $A/prog -DCMAKE_PREFIX_PATH=$A/install -DCMAKE_BUILD_TYPE=Release > prog.log 2>&1
cmake --build $A/prog -j4 >> prog.log 2>&1 || { grep -m10 error prog.log; exit 1; }
ls -l $A/prog/*_adios
