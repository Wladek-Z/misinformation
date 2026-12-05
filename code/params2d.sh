#!/bin/bash

for x in $(seq 1 1 20);
do
    for y in $(seq 0.01 0.01 0.2);
    do
        echo "$x" >> 'parameter_files/DCSB m.txt'
        echo "$y" >> 'parameter_files/DCSB nu.txt'
    
    done
done