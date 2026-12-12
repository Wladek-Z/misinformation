#!/bin/bash

for x in $(seq 2 1 20);
do
    for y in $(seq 0.00 0.02 0.36);
    do
        echo "$x" >> 'parameter_files/SWSF m.txt'
        echo "$y" >> 'parameter_files/SWSF mu.txt'
    
    done
done