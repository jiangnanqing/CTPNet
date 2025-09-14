model_name=Wise3

root_path_name=/data/songzy/workshop/data/time_series/long_tf/weather/

data_path_name=weather.csv
model_id_name=weather
data_name=custom

mkdir -p logs/$model_id_name/
seq_len=96
for pred_len in 96 192 336 720; do
  for random_seed in 2024; do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --patch_len 4 \
      --d_model 256 \
      --enc_in 21 \
      --cycle 144 \
      --train_epochs 30 \
      --patience 5 \
      --dropout 0.5 \
      --itr 1 --batch_size 64 --learning_rate 0.001 --random_seed $random_seed | tee logs/$model_id_name/$model_id_name'_'$seq_len'_'$pred_len'_s'$random_seed.log
  done
done
