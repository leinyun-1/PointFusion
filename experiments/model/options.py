import configargparse

def print_options(self, opt):
    message = ''
    message += '----------------- Options ---------------\n'
    for k, v in sorted(vars(opt).items()):
        comment = ''
        default = self.parser.get_default(k)
        if v != default:
            comment = '\t[default: %s]' % str(default)
        message += '{:>25}: {:<30}{}\n'.format(str(k), str(v), comment)
    message += '----------------- End -------------------'
    print(message)

def parse_config(argv=None):
    arg_formatter = configargparse.ArgumentDefaultsHelpFormatter
    cfg_parser = configargparse.DefaultConfigFileParser
    description = 'project'
    parser = configargparse.ArgParser(formatter_class=arg_formatter,
                                      config_file_parser_class=cfg_parser,
                                      description=description,
                                      prog='PointFusion')

    # general settings                              
    parser.add_argument('--config', is_config_file=True, help='config file path')
    parser.add_argument('--name',type=str,default='PointFusion')
    parser.add_argument('--topic',type=str,default='point_vae')

    # dataset related
    parser.add_argument('--dataroot',type=str,default='/nfsdata/datasets/3DHuman/MVHuman_DATASET/THuman2/Res1024/0418/')
    #parser.add_argument('--dataroot',type=str,default='/home/leinyun/winshare_1/dataset/Thuman2.1_norm/')
    parser.add_argument('--view_num',type=int,default=1)
    parser.add_argument('--load_size',type=int,default=512)
    parser.add_argument('--num_threads',type=int,default=6)
    #parser.add_argument('--yaw_list',type=int,nargs='+',default=[0,6,12,18,24,30,36,42])
    parser.add_argument('--yaw_list',type=int,nargs='+',default=[0])
    parser.add_argument('--batch_size',type=int,default=1)
    parser.add_argument('--patch_nums',type=int,default=1)
    parser.add_argument('--num_sample_inout',type=int,default=8196)
    parser.add_argument('--sigma',type=int,default=0.02)

    # train related
    parser.add_argument('--savepath',type=str,default='/home/leinyun/winshare/results_2/point_fusion')
    parser.add_argument('--log_path',type=str,default='./log')
    parser.add_argument('--model_path',type=str,default='/home/leinyun/winshare/results_2/point_fusion/point_vae_pvcnn/model/netG_best')
    parser.add_argument('--gpu_ids',type=str,default='0')
    parser.add_argument('--learning_rate',type=float,default=0.001)
    parser.add_argument('--num_epoch',type=int,default=1000)
    parser.add_argument('--freq_plot',type=int,default=1)
    parser.add_argument('--freq_test',type=int,default=3)
    parser.add_argument('--time_length',type=int,default=1)
    parser.add_argument('--freq_save_ply',type=int,default=30)

    # scheduler related
    # parser.add_argument('--beta_start',type=float,default=1e-5,help='0.00085')
    # parser.add_argument('--beta_end',type=float,default=8e-3,help='0.012')
    # parser.add_argument('--beta_schedule',type=str,default='linear',help='custom')
    parser.add_argument('--beta_start',type=float,default='0.00085')
    parser.add_argument('--beta_end',type=float,default='0.012')
    parser.add_argument('--beta_schedule',type=str,default='linear')

    # predictor related
    parser.add_argument('--predictor_inchannel',type=int,default=3)
    parser.add_argument('--num_points',type=int,default=16384)

    # eval related
    parser.add_argument('--num_inference_steps',type=int,default=500)
    parser.add_argument('--use_octree',type=int,default=1)

    args, _ = parser.parse_known_args()
    return args





