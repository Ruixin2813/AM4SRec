from recbole.quick_start import run_recbole
import logging

def run_experiments():
    # 1. 定义实验模型和数据集
    model_name = 'AM4SRec'
    # dataset_name = 'electronics'
    dataset_name = 'art'
    # dataset_name = 'office'
    config_file = 'am4srec_test.yaml'
    
    # 2. 定义你想测试的参数组合 [idt_len, idv_len]
    # 你可以根据需要添加更多组合
    test_params = []

    results = []

    for i, params in enumerate(test_params):
        # --- 核心修复代码：强制释放之前的 Log 句柄 ---
        logger = logging.getLogger()
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
        # ------------------------------------------
        print(f"\n{'='*20} 正在运行第 {i+1}/{len(test_params)} 组实验 {'='*20}")
        print(f"当前参数配置: {params}")

        # 3. 构建当前实验的 parameter_dict
        # 建议在这里固定 seed=2026 保证可重复性
        parameter_dict = {
            'idt_len': params['idt_len'],
            'idv_len': params['idv_len'],
            'ml_lambda': params['ml_lambda'],
            'cmcl_lambda': params['cmcl_lambda'],
            'tau' : params['tau'],
            'temper' : params['temper'],
            'norm_lambda': params['norm_lambda'],
            'merged_att_layers':params['merged_att_layers'],
            'n_exps': params['n_exps'],
            'learning_rate': params['learning_rate'],
            'train_batch_size': params['train_batch_size'],
            'mt_flag': True,
            'sm_flag': True,
            'fuse_flag': True,
            'weighted_score_flag': True,
            'alpha_flag': True,
            'ml_lambda': ,
            'cmcl_lambda': ,
            'seed': 2026,
            'hidden_size': 64,
            'inner_size' : 64,
            'n_layers' : , 
            'hidden_dropout_prob' : 0.1, 
            'attn_dropout_prob' : 0.1,
            'hidden_act' : 'sigmoid',
            'layer_norm_eps': 1e-6,
            'loss_type': 'CE',
            # 'loss_type': 'BPR',
            #    'train_neg_sample_args': 
            #       {'distribution': 'uniform' ,        # (str) The distribution of negative items.
            #       'sample_num': 32       ,          # (int) The sampled num of negative items.
            #       'alpha': 1.0       ,             # (float) The power of sampling probability for popularity distribution.
            #       'dynamic': False   ,             # (bool) Whether to use dynamic negative sampling.
            #       'candidate_num': 32  },
            #    'valid_neg_sample_args': 
            #       {'distribution': 'uniform' ,        # (str) The distribution of negative items.
            #       'sample_num': 32  },
            #    'test_neg_sample_args': 
            #       {'distribution': 'uniform' ,        # (str) The distribution of negative items.
            #       'sample_num': 32  },
            # 'eval_args': {'split': {'LS':'valid_and_test'},'group_by': 'none','order': 'RO','mode': 'full'}
            "lambda" : 0.01,
            "num_imagtokens" : 15,
            "train_stage" : "pretrain",
            # "train_stage" : 'finetune',
            #  "url_file": "sport",
            "adaptor_dropout_prob":0.2,
        }

        # 4. 执行训练
        try:
            # run_recbole 会返回最终的评估结果字典
            result = run_recbole(
                model=model_name,
                dataset=dataset_name,
                config_file_list=['am4srec_test.yaml'],
                config_dict=parameter_dict
            )
            
            # 将参数和结果合并，方便后续对比
            summary = {**params, **result['test_result']}
            results.append(summary)
            
        except Exception as e:
            print(f"实验 {params} 运行出错: {e}")
        finally:
            import torch
            torch.cuda.empty_cache() # 每一轮结束都清理显存

if __name__ == '__main__':
    run_experiments()