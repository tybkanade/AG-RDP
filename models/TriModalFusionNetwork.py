# -*- coding: utf-8 -*-
"""
CMAA：三模态（CT / 冰冻 WSI / 术后 WSI）融合网络。

    fusion(ct_feat, intra_wsi, post_wsi, modality_mask)
        已编码好的三个 [B,D] 特征 -> 线性投影 -> L 层门控跨模态注意力 -> 逐模态打分加权 -> 分类
        Stage-3 只调用这一部分（post_wsi 换成扩散生成的 x0_gen）。
    forward(CT, intra_wsi, post_wsi_list, modality_mask)
        端到端：内部用自带的 CTEncoder / TitanAgg 编码后再 fusion
        （train.py trimodal 使用真实术后 WSI，作为 Stage-2 的蒸馏教师）。
"""
from typing import Optional

import torch
from torch import nn

from models.common.common import Classifier, LinearHead, TitanWithAggregator
from models.common.cross_modal import CrossModalAttentionStack, ModalityScoreFusion, _linear_proj
from models.common.slide_fusion import SlideFusion
from models.encoder.ctEncoder import CtEncoder
from utils.utils import _load_pretrained_ct_encoder, _load_pretrained_agg


class CMAA(nn.Module):
    """
    论文 Sec. III-C 的 CMAA（组件见 models/common/cross_modal.py）。

    forward 输入：
        CT:            [B,1,T,H,W]
        intra_wsi:     [B,768]            冰冻 WSI slide 特征
        post_wsi_list: List[List[Tensor]] 每个样本若干张术后切片特征，经 TitanAgg 聚合
    输出：dict（logits / 融合特征 / 模态权重 / 各单模态 logits）
    """
    def __init__(
        self,
        ct_config,
        fusion_cfg,
        # 术后 WSI 聚合器
        wsi_agg: str = "new_hybrid",

        # 预训练路径
        ct_pretrained_path: Optional[str] = None,
        agg_pretrained_path: Optional[str] = None,
    ):
        super().__init__()

        self.cfg = fusion_cfg
        d = self.cfg.input_dim

        # =============== 术后 WSI 聚合器（多切片） ===============
        self.TitanAgg = TitanWithAggregator(agg=wsi_agg)

        if agg_pretrained_path:
            _load_pretrained_agg(self.TitanAgg, agg_pretrained_path)

        # =============== CT 编码器 ===============
        self.CTEncoder = CtEncoder(config=ct_config)

        if ct_pretrained_path:
            _load_pretrained_ct_encoder(self.CTEncoder, ct_pretrained_path)

        L = getattr(self.cfg, "cmaa_layers", 2)
        H = getattr(self.cfg, "cmaa_heads", 8)
        drop = getattr(self.cfg, "cmaa_dropout", 0.1)
        method = getattr(self.cfg, "fusion_type", "cmaa")
        print(f"[Fusion] {method} L={L} H={H}")

        # =============== 三模态投影 ===============
        self.proj_ct = _linear_proj(d, d)
        self.proj_post = _linear_proj(d, d)
        self.proj_intra = _linear_proj(d, d)

        # =============== 跨模态交互模块 ===============
        if method == "cmaa":
            self.cmt = CrossModalAttentionStack(d_model=d, nhead=H, num_layers=L, dropout=drop)
            self.modal_fusion = ModalityScoreFusion(d_model=d, hidden=self.cfg.cmaa_score_hidden)
        else:
            self.cmt = None
            self.modal_fusion = SlideFusion(method, d, 3, 0, H, drop)

        # =============== 分类 head（融合 + 单模态） ===============
        self.head_fuse = Classifier(
            tri_dim=d,
            num_classes=self.cfg.num_classes,
            dropout=self.cfg.dropout,
            hidden_ratio=self.cfg.classifier_hidden_ratio,
        )

        self.head_ct = LinearHead(in_dim=d, out_dim=self.cfg.num_classes)
        self.head_post = LinearHead(in_dim=768, out_dim=self.cfg.num_classes)
        self.head_intra = LinearHead(in_dim=768, out_dim=self.cfg.num_classes)


    # ---------------------------------------------------------
    # 聚合术后 WSI
    # ---------------------------------------------------------
    def _agg_post(self, post_wsi_list):
        out = []
        for feats in post_wsi_list:
            logit, z = self.TitanAgg(feats)    # z: [1,768]
            out.append(z)
        return torch.cat(out, dim=0)

    def fusion(self, ct_feat, intra_wsi, post_wsi, modality_mask=None):
        """
        ct_feat: [B,D]
        intra_wsi: [B,D]
        post_wsi: [B,D]

        modality_mask:
            [B,3]，外部传入顺序为：
                [CT, intra, post]

            进入 CMAA 内部后会转换为 token 顺序：
                [intra, post, CT]
        """

        ct_tok = self.proj_ct(ct_feat)
        post_tok = self.proj_post(post_wsi)
        intra_tok = self.proj_intra(intra_wsi)

        token_mask = None

        if modality_mask is not None:
            modality_mask = modality_mask.to(ct_tok.device).bool()

            if modality_mask.shape != (ct_feat.size(0), 3):
                raise ValueError(
                    f"modality_mask must be [B,3] in order [CT,intra,post], "
                    f"but got {tuple(modality_mask.shape)}"
                )

            # 外部顺序：[CT, intra, post]
            # CMAA 内部 token 顺序：[intra, post, CT]
            token_mask = modality_mask[:, [1, 2, 0]]

        tokens = torch.stack([intra_tok, post_tok, ct_tok], dim=1)
        if token_mask is not None:
            tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0)
        intra_tok, post_tok, ct_tok = tokens.unbind(dim=1)
        cmt_out = self.cmt(tokens, token_mask=token_mask) if self.cmt is not None else tokens
        if token_mask is not None:
            cmt_out = cmt_out * token_mask.unsqueeze(-1).to(cmt_out.dtype)
        z_fuse, alpha = self.modal_fusion(cmt_out, token_mask=token_mask)

        # ========== 分类输出 ==========
        # 只有 logits 参与训练损失；单模态 logits 仅供分析。
        # 注意 head_intra / head_post 作用在投影前的原始特征上，未按 modality_mask 置零。
        logits = self.head_fuse(z_fuse)

        logits_intra = self.head_intra(intra_wsi)
        logits_post = self.head_post(post_wsi)
        logits_ct = self.head_ct(ct_tok)

        return {
            "logits": logits,
            "fusion_feature": z_fuse,

            # 原始 CMAA token 顺序：[intra, post, CT]
            "modal_alpha": alpha,

            # 更直观顺序：[CT, intra, post]
            "modal_alpha_ct_intra_post": alpha[:, [2, 0, 1]] if alpha is not None else None,

            "CT_feature": ct_tok,
            "PostWSI_feature": post_tok,
            "IntraWSI_feature": intra_tok,

            "CT_logits": logits_ct,
            "POST_logits": logits_post,
            "INTRA_logits": logits_intra,

            "cmaa_token_mask": token_mask,
        }


    def forward(self, CT, intra_wsi, post_wsi_list, modality_mask=None):
        device = next(self.parameters()).device
        # 术后切片特征通常是 CPU 上的 List[List[Tensor]]，逐个搬到模型所在设备
        self.TitanAgg.to(device)
        if hasattr(self.TitanAgg, "aggregator"):
            self.TitanAgg.aggregator.to(device)
        if isinstance(post_wsi_list, list):
            for i in range(len(post_wsi_list)):
                post_wsi_list[i] = [x.to(device) for x in post_wsi_list[i]]
        elif isinstance(post_wsi_list, torch.Tensor):
            post_wsi_list = post_wsi_list.to(device)

        # ========== 1. 术后 WSI 多片聚合 ==========
        post_wsi = self._agg_post(post_wsi_list)      # [B,768]

        # ========== 2. 冰冻（术中）WSI 单向量 ==========
        intra_wsi = intra_wsi.to(device)              # [B,768]

        # ========== 3. 编码 CT ==========
        ct_feat = self.CTEncoder(CT)

        return self.fusion(
            ct_feat,
            intra_wsi,
            post_wsi,
            modality_mask=modality_mask,
        )
