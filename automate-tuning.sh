#!/bin/bash

# Hyper-parameter tune via grid search

source ./venv/bin/activate

# optims=('adam' 'sgd' 'lamb' 'rmsprop')
# act_funcs=('mish' relu' 'leaky-relu' 'sigmoid')
# num_layers=(1 3 5 10)
# dropout=(0.0 0.1 0.25 0.50)

random_seeds=(11 22 33)
for r in "${random_seeds[@]}"; do
	batch_sizes=(16 32 64 128)
	for b in "${batch_sizes[@]}"; do
		learning_rates=(0.1 0.01 0.001 0.0001)
		for l in "${learning_rates[@]}"; do
			weight_decay=(0.0 0.1 0.25 0.50)
			for w in "${weight_decay[@]}"; do
				early_stopping_patiences=(10 20 40)
				for e in "${early_stopping_patiences[@]}"; do
					# Run program
					./venv/bin/python3 main.py --random_seed $r --batch_size $b --learning_rate $l --weight_decay $w --early_stopping_patience $e
				done
			done
		done
	done
done

echo "Done!"
