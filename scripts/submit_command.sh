#!/bin/bash
N=10
for ((i=1;i<=N;i++)); do
	echo "submit $i of $N"
	$1
	sleep 0.05
done
