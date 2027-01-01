#!/usr/bin/env bash

NP=${NP:-8}

for refinement in 3 4 5 6; do
for method in  gmg-gc; do
  for boundary_case in free-surface no-slip free-slip partial-free-slip partial-set open ; do
      cat "${boundary_case}.prm" > current.prm
      cat ${method}.prm.part >> current.prm
      cat >>current.prm<<PRM
    subsection Mesh refinement 
    set Initial global refinement = ${refinement}
    set Initial adaptive refinement = 0
    end 
PRM

    mpirun -n "${NP}" ./aspect-release current.prm \
      | tee "log-${method}-${boundary_case}-ref${refinement}.txt"
  done
  done
done
