class Config:
    #random seed
    rs = 42

    # data & target
    file_name = 'spy_data.csv'
    features = ['log_ret', 'rv5', 'bv']
    target = "log_ret"

    # training config
    window_size = 21
    batch_size = 32
    train_test_ratio = 0.8

    #model hyperparam
    hidden_dim = 256
    opt_lr = 0.001
    num_epoch = 40
    loss_weight = [10, 2, 1] # 1%, 5%, 10%

    # model weight saving path
    saving_path = 'checkpts'