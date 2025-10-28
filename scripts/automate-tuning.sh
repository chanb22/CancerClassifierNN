#!/bin/bash

# Hyper-parameter tune via grid search

source ./venv/bin/activate

random_seeds=(11 22 33)
for r in "${random_seeds[@]}"; do
	batch_sizes=(16 32 64 128)
	for b in "${batch_sizes[@]}"; do
		learning_rates=(0.1 0.01 0.001 0.0001)
		for l in "${learning_rates[@]}"; do
			optims=('adam' 'sgd' 'rmsprop')
			for o in "${optims[@]}"; do
				num_layers=(1 3 5 10)
				for n in "${num_layers[@]}"; do
					act_funcs=('relu' 'leaky-relu' 'mish')
					for a in "${act_funcs[@]}"; do
						dropouts=(0.0 0.1 0.25 0.5)
						for d in "${dropouts[@]}"; do
							./venv/bin/python3 main.py --random_seed $r --batch_size $b --learning_rate $l --optimizer $o --num_layers $n --act_func $a --dropout $d
						done
					done
				done
			done
		done
	done
done

echo "Done!"
