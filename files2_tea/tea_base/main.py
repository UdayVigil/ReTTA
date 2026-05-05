import os
import logging

import torch
from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model


from core.eval import evaluate_ori, evaluate_ood
from core.calibration import calibration_ori
from core.config import cfg, load_cfg_fom_args
from core.utils import set_seed, set_logger
from core.model import build_model_wrn2810bn, build_model_res18bn, build_model_res50gn, build_model_res50bn
from core.setada import *
from core.setada_hf import setup_hf_ws_tta
from core.setada_hf_buf import setup_hf_ws_tta_buf
from core.setada_hf_mn import setup_hf_ws_tta_mn
from core.setada_hf_zll import setup_hf_ws_tta_zll

logger = logging.getLogger(__name__)

def main():
    load_cfg_fom_args()
    set_seed(cfg)
    set_logger(cfg)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # configure base model
    if 'BN' in cfg.MODEL.ARCH:
        if cfg.CORRUPTION.DATASET == 'cifar10' and cfg.MODEL.ARCH == 'WRN2810_BN':
            # use robustbench
            model = 'Standard'
            base_model = load_model(model, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions).to(device)
        elif cfg.MODEL.ARCH == 'ResNet50_BN':
            large_input = cfg.CORRUPTION.IMG_SIZE >= 64
            base_model = build_model_res50bn(cfg.CORRUPTION.NUM_CLASSES, large_input=large_input).to(device)
            ckpt_dataset = 'cifar10_res50' if cfg.CORRUPTION.DATASET == 'cifar10' else cfg.CORRUPTION.DATASET
            ckpt = torch.load(os.path.join(cfg.CKPT_DIR, '{}/{}.pth'.format(ckpt_dataset, cfg.MODEL.ARCH)), map_location='cpu')
            state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
            # remap torchvision naming (downsample/fc) to our ResNet naming (shortcut/linear)
            remapped = {}
            for k, v in state_dict.items():
                k = k.replace('downsample', 'shortcut').replace('fc.', 'linear.')
                # drop num_batches_tracked — not used in our BN
                if 'num_batches_tracked' not in k:
                    remapped[k] = v
            base_model.load_state_dict(remapped, strict=False)
        elif cfg.CORRUPTION.DATASET == 'cifar100' and cfg.MODEL.ARCH == 'WRN2810_BN':
            # use robustbench Hendrycks2020AugMix_WRN for CIFAR-100
            base_model = load_model('Hendrycks2020AugMix_WRN', cfg.CKPT_DIR, 'cifar100', ThreatModel.corruptions).to(device)
        elif cfg.CORRUPTION.DATASET == 'tin200' and cfg.MODEL.ARCH == 'WRN2810_BN':
            # WRN-28-10 for TinyImageNet — load from ckpt if available
            ckpt_path = os.path.join(cfg.CKPT_DIR, 'tin200/WRN2810_BN.pth')
            base_model = build_model_wrn2810bn(cfg.CORRUPTION.NUM_CLASSES).to(device)
            ckpt = torch.load(ckpt_path, map_location='cpu')
            state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
            base_model.load_state_dict(state_dict)
        elif cfg.CORRUPTION.DATASET == 'pacs' or cfg.CORRUPTION.DATASET == 'mnist' :
            base_model = build_model_res18bn(cfg.CORRUPTION.NUM_CLASSES).to(device)
            ckpt = torch.load(os.path.join(cfg.CKPT_DIR ,'{}/{}.pth'.format(cfg.CORRUPTION.DATASET, cfg.MODEL.ARCH)))
            base_model.load_state_dict(ckpt['state_dict'])
        else:
            raise NotImplementedError
    elif 'GN' in cfg.MODEL.ARCH:
        group_num=int(cfg.MODEL.ARCH.split("_")[-1])
        base_model = build_model_res50gn(group_num, cfg.CORRUPTION.NUM_CLASSES).to(device)
        ckpt = torch.load(os.path.join(cfg.CKPT_DIR ,'{}/{}.pth'.format(cfg.CORRUPTION.DATASET, cfg.MODEL.ARCH)))
        base_model.load_state_dict(ckpt['state_dict'])
    else:
        raise NotImplementedError

    # configure tta model
    if cfg.MODEL.ADAPTATION == "source":
        logger.info("test-time adaptation: NONE")
        model = setup_source(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "norm":
        logger.info("test-time adaptation: NORM")
        model = setup_norm(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "tent":
        logger.info("test-time adaptation: TENT")
        model = setup_tent(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "eta":
        logger.info("test-time adaptation: ETA")
        model = setup_eata(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "eata":
        logger.info("test-time adaptation: EATA")
        model = setup_eata(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "energy":
        logger.info("test-time adaptation: ENERGY")
        model = setup_energy(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "energy_warmstart":
        logger.info("test-time adaptation: ENERGY_WARMSTART")
        model = setup_energy_warmstart(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "sar":
        logger.info("test-time adaptation: SAR")
        model = setup_sar(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "shot":
        logger.info("test-time adaptation: SHOT")
        model = setup_shot(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "pl":
        logger.info("test-time adaptation: PL")
        model = setup_pl(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "hf_ws_tta":
        logger.info("test-time adaptation: HF-WS-TTA")
        model = setup_hf_ws_tta(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "hf_ws_tta_buf":
        logger.info("test-time adaptation: HF-WS-TTA-Buf")
        model = setup_hf_ws_tta_buf(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "hf_ws_tta_mn":
        logger.info("test-time adaptation: HF-WS-TTA-MN")
        model = setup_hf_ws_tta_mn(base_model, cfg, logger)
    elif cfg.MODEL.ADAPTATION == "hf_ws_tta_zll":
        logger.info("test-time adaptation: HF-WS-TTA-ZLL")
        model = setup_hf_ws_tta_zll(base_model, cfg, logger)
    else:
        raise NotImplementedError
    
    # evaluate on each severity and type of corruption in turn
    evaluate_ood(model, cfg, logger, device)
    evaluate_ori(model, cfg, logger, device)
    if cfg.MODEL.ADAPTATION in ("hf_ws_tta", "hf_ws_tta_buf", "hf_ws_tta_mn", "hf_ws_tta_zll") and hasattr(model, "get_stats"):
        logger.info("%s stream stats: %s", cfg.MODEL.ADAPTATION.upper(), model.get_stats())
    # evaluate_adv(base_model, model, cfg, logger, device)
    # calibration_ori(model, cfg, logger, device)

if __name__ == '__main__':
    main()
