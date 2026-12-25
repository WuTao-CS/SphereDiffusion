from share import *
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from tutorial_dataset import MyDataset, CannyDataset, Perspect2PanoDataset, PerspectMask2PanoDataset, PerspectMaskCLIP2PanoDataset, NewPerspectMaskCLIP2PanoDataset, NewMaskCLIP2PanoDataset
from cldm.model import create_model, load_state_dict
from pytorch_lightning.callbacks import ModelCheckpoint
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='ControlNet')
    parser.add_argument('--config-file', metavar="FILE",
                        default='models/cldm_v15_clip_new_resize_contrastive_dcn3_rotate.yaml',
                        help='config file path')
    # checkpoint and log
    parser.add_argument('--mode', type=str, default='newperspectmaskclip',
                        help='data format')
    parser.add_argument('--pretrain', type=str, default='./models/control_sd15_ini_resize_zero_dcn3_constractive.ckpt',
                        help='put the path to pre_train weight if needed')
    parser.add_argument('--resume', type=str, default=None,
                        help='put the path to resuming file if needed')
    parser.add_argument('--log-iter', type=int, default=1000,
                        help='print log every log-iter')
    parser.add_argument('--save-path', type=str, default='./checkpoints_debug/',
                        help='path to save checkpoints')
    parser.add_argument('--rotate', dest='rotate', action='store_true', default=True)
    parser.add_argument('--no-rotate', dest='rotate', action='store_false')
    parser.add_argument('--x', type=int, default=10)
    parser.add_argument('--y', type=int, default=10)
    parser.add_argument('--z', type=int, default=360)
    # training
    parser.add_argument('--bs', type=int, default=4,
                        help='per card batchsize')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='learning rate')
    parser.add_argument('--num-workers', type=int, default=8,
                        help='dataloader num_workers')

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    # Configs
    resume_path = args.pretrain
    batch_size = args.bs
    learning_rate = args.lr
    sd_locked = True
    only_mid_control = False

    # First use cpu to load models. Pytorch Lightning will automatically move it to GPUs.
    model = create_model(args.config_file).cpu()
    model.load_state_dict(load_state_dict(resume_path, location='cpu'), strict=True)
    model.learning_rate = learning_rate
    model.sd_locked = sd_locked
    if sd_locked:
        model.model.diffusion_model.requires_grad_(False)
    model.only_mid_control = only_mid_control

    checkpoint_callback = ModelCheckpoint(
        save_last=True,
        save_top_k=1,
        monitor="epoch",
        mode="max",
        dirpath=args.save_path,
        filename="ControlNet-{epoch:02d}-{global_step}",
    )
    # Misc
    if args.mode == 'canny':
        print("Using Canny Dataset")
        dataset = CannyDataset()
    elif args.mode == 'perspect':
        print("Using Perspective Dataset")
        dataset = Perspect2PanoDataset()
    elif args.mode == 'perspectmask':
        print("Using Perspective Mask Dataset")
        dataset = PerspectMask2PanoDataset()
    elif args.mode == 'perspectmaskclip':
        print("Using Perspective Mask CLIP Dataset")
        print("args.rotate: ", args.rotate)
        dataset = PerspectMaskCLIP2PanoDataset(args.rotate, args.x, args.y, args.z)
    elif args.mode == 'newperspectmaskclip':
        print("Using New Perspective Mask CLIP Dataset")
        print("args.rotate: ", args.rotate)
        dataset = NewPerspectMaskCLIP2PanoDataset(
            args.rotate, args.x, args.y, args.z)
    elif args.mode == 'newmaskclip':
        print("Using New Mask CLIP Dataset")
        print("args.rotate: ", args.rotate)
        dataset = NewMaskCLIP2PanoDataset(
            args.rotate, args.x, args.y, args.z)
    else:
        dataset = MyDataset()
    dataloader = DataLoader(dataset, num_workers=args.num_workers,
                            batch_size=batch_size, shuffle=True)

    trainer = pl.Trainer(accelerator="gpu", devices=-1, strategy="ddp",
                         max_epochs=20, log_every_n_steps=args.log_iter, callbacks=[checkpoint_callback])
    if args.resume is not None:
        trainer.fit(model, dataloader, ckpt_path=args.resume)
    else:
        trainer.fit(model, dataloader)


if __name__ == "__main__":
    main()
