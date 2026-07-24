from recbole.quick_start import run_recbole

run_recbole(
    model='GRU4Rec',
    dataset='riiid',
    config_dict={
        'train_neg_sample_args': None,
        'TIME_FIELD': 'timestamp',
        'load_col': {
            'inter': ['user_id', 'item_id', 'rating', 'timestamp']
        }
    }
)