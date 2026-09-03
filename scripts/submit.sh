#!/bin/bash
N=10
for ((i=1;i<=N;i++)); do
	echo "submit $i of $N"
	invoke submitsweep --name="gabrielruge-technical-university-of-denmark/graph_overparam/z36x2xts" --jobname="cham_full"
	sleep 0.05
done
