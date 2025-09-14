model_name=Wise3

root_path_name=/data/songzy/workshop/data/time_series/long_tf/solar/

data_path_name=solar_AL.txt
model_id_name=Solar
data_name=Solar

seq_len=96
mkdir -p logs/$model_id_name/

for pred_len in 96; do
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
      --d_model 128 \
      --patch_len 24 \
      --enc_in 137 \
      --cycle 144 \
      --train_epochs 30 \
      --patience 5 \
      --use_revin 0 \
      --itr 1 --batch_size 64 --learning_rate 0.003 --random_seed $random_seed | tee logs/$model_id_name/$model_id_name'_'$seq_len'_'$pred_len'_s'$random_seed.log
  done
done

for pred_len in 192 336 720; do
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
      --d_model 512 \
      --patch_len 24 \
      --enc_in 137 \
      --cycle 144 \
      --train_epochs 30 \
      --patience 5 \
      --use_revin 0 \
      --itr 1 --batch_size 64 --learning_rate 0.003 --random_seed $random_seed | tee logs/$model_id_name/$model_id_name'_'$seq_len'_'$pred_len'_s'$random_seed.log
  done
done
