"""NormWear foundation model: self-contained CWT + Vision-Transformer implementation.

Contains the NormWear backbone, the NormWearModel wrapper that handles the CWT
spectrogram computation, and the NormWearClassifier used by the benchmarking pipeline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import signal
import torchaudio.transforms as T
from timm.models.vision_transformer import Block


# ============================================================================
# POSITIONAL EMBEDDING UTILITIES
# ============================================================================

def get_2d_sincos_pos_embed_flexible(embed_dim, grid_size, cls_token=False):
    """
    grid_size: tuple (height, width) of the grid
    return: pos_embed [grid_size[0]*grid_size[1], embed_dim] or [1+grid_size[0]*grid_size[1], embed_dim] (w/ or w/o cls_token)
    """
    if isinstance(grid_size, int):
        grid_size = (grid_size, grid_size)

    grid_h = np.arange(grid_size[0], dtype=np.float32)
    grid_w = np.arange(grid_size[1], dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size[1], grid_size[0]])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

# ============================================================================
# PATCH EMBEDDING UTILITIES
# ============================================================================

class PatchEmbed_new(nn.Module):
    """ CWT Spectrogram to Patch Embedding """
    def __init__(self, img_size=(387, 65), patch_size=(9, 5), in_chans=3, embed_dim=768, stride=None):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size

        self.patch_hw = (
            (img_size[0] - patch_size[0]) // self.stride[0] + 1,
            (img_size[1] - patch_size[1]) // self.stride[1] + 1
        )
        self.num_patches = self.patch_hw[0] * self.patch_hw[1]

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=self.stride)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # B, N, C
        return x

    def get_output_shape(self, img_size, device=torch.device('cpu')):
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        dummy_input = torch.zeros(1, 3, img_size[0], img_size[1], device=device)
        output = self.proj(dummy_input)
        return output.shape

class PatchEmbed_ts(nn.Module):
    """ Time Series to Patch Embedding """
    def __init__(self, seq_len, patch_size, embed_dim, stride=None):
        super().__init__()
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.stride = stride if stride is not None else patch_size

        self.num_patches = (seq_len - patch_size) // self.stride + 1
        self.proj = nn.Conv1d(1, embed_dim, kernel_size=patch_size, stride=self.stride)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # Add channel dimension
        x = self.proj(x).transpose(1, 2)  # B, N, C
        return x

# ============================================================================
# NORMWEAR CORE COMPONENTS
# ============================================================================

class Spatial_recon(nn.Module):
    def __init__(self, nvar=4, embed_dim=512, inter_dim=256):
        super(Spatial_recon, self).__init__()
        self.norm = nn.BatchNorm1d(nvar * embed_dim)
        self.conv1 = nn.Conv1d(in_channels=nvar * embed_dim, out_channels=inter_dim, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=inter_dim, out_channels=nvar, kernel_size=1)
        self.gelu = nn.GELU()
        self.nvar = nvar

    def forward(self, x):
        '''Input: x: bs*nvar x 512 x L'''
        _, E, L = x.shape
        x = torch.reshape(x, (-1, self.nvar*E, L))  # bs, nvar*E, L
        x = self.norm(x)
        x = self.conv1(x)
        x = self.gelu(x)
        x = self.conv2(x)
        return x  # bs x nvar x L

class EncoderLayer(nn.Module):
    def __init__(self, embed_dim=768, norm_layer=nn.LayerNorm, num_heads=12, nvar=4,
                 mlp_ratio=4.0, qkv_bias=True, drop=0.1, fuse_frequency=2, curr_layer=0,
                 no_fusion=False, mean_fuse=False):
        super().__init__()
        self.no_fusion = no_fusion
        self.mean_fuse = mean_fuse
        self.curr_layer = curr_layer
        self.fuse_frequency = fuse_frequency
        self.nvar = nvar

        self.variate_encoder = Block(dim=embed_dim, num_heads=num_heads,
                                   mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                                   norm_layer=norm_layer)

        if self.curr_layer % self.fuse_frequency == 0:
            self.cls_fusion = Block(dim=embed_dim, num_heads=num_heads,
                                  mlp_ratio=mlp_ratio, qkv_bias=qkv_bias)

    def forward(self, x):
        '''Input: x: bs*n_vars x L+1 x E'''
        _, N, E = x.shape
        x_out = self.variate_encoder(x)  # bs * nvars, L+1, E

        # cls fusion
        if self.curr_layer % self.fuse_frequency == 0 and not self.no_fusion:
            x_out = torch.reshape(x_out, (-1, self.nvar, N, E))   # z: [bs x nvars x num_patch x E]
            patch_tokens = x_out[:, :, 1:, :]

            # fetch token
            if self.mean_fuse:
                cls = x_out.mean(dim=2)
            else:
                cls = x_out[:, :, 0, :]  # bs x n_vars x E

            # forward and replace
            cls = self.cls_fusion(cls).unsqueeze(2)  # bs x n_vars x 1 x E
            x_out = torch.cat((cls, patch_tokens), dim=2)
            bs, n_vars, N, E = x_out.shape
            x_out = torch.reshape(x_out, (bs*n_vars, N, E))  # bs * nvars, L+1, E

        return x_out

# ============================================================================
# CWT UTILITIES
# ============================================================================

def ricker_wavelet(points, scale):
    """Generate the Ricker (Mexican hat) wavelet for a given scale."""
    A = 2 / (torch.sqrt(3 * scale) * torch.pi**0.25)  # Normalization factor
    wsq = scale**2
    vec = torch.arange(0, points, device=scale.device) - (points - 1.0) / 2
    xsq = vec**2
    mod = (1 - xsq / wsq)
    gauss = torch.exp(-xsq / (2 * wsq))
    wavelet = A * mod * gauss
    return wavelet

def cwt_ricker(x, lowest_scale, largest_scale, step=1, wavelet_len=100):
    """Compute the CWT using the Ricker wavelet in PyTorch."""
    batch_size, sequence_length = x.shape
    x = x.unsqueeze(1)  # Add channel dimension

    # Generate scales
    scales = torch.arange(lowest_scale, largest_scale + step, step, device=x.device)
    num_scales = scales.shape[0]

    # Prepare the wavelet basis for each scale
    wavelet_len = min(10*largest_scale, sequence_length)
    wavelets = torch.stack([ricker_wavelet(wavelet_len, scale) for scale in scales])
    wavelets = wavelets.view(num_scales, 1, -1)  # (num_scales, 1, wavelet_len)

    # Perform convolution for each scale
    cwt_output = F.conv1d(x, wavelets, padding=wavelet_len // 2)
    return cwt_output

def cwt_wrap(x, lowest_scale, largest_scale, step=1, wavelet_len=100):
    """CWT wrapper with derivative features."""
    # x: bn, L -> return: bn, 3, L, n_mels
    d1 = x[:, 1:] - x[:, :-1]  # bn, L-1
    d2 = d1[:, 1:] - d1[:, :-1]  # bn, L-2
    x = torch.stack([x[:, 2:], d1[:, 1:], d2]).float().permute(1, 0, 2)  # bn, 3, L-1
    bn, n_, new_L = x.shape
    cwt_res = cwt_ricker(x.reshape(bn*n_, new_L), lowest_scale, largest_scale, step=step, wavelet_len=wavelet_len)
    _, n_scale, new_L = cwt_res.shape
    return cwt_res.reshape(bn, n_, n_scale, new_L).permute(0, 1, 3, 2)  # bn, 3, L, n_mels

def wt(ts, lf=0.1, hf=65):
    """Continuous wavelet transform using scipy."""
    cwtmatr = signal.cwt(ts, signal.ricker, np.arange(lf, hf))
    return cwtmatr  # [F, L]

def spec_cwt(audio_data):
    """Compute CWT spectrogram with derivatives."""
    # audio_data: [nvar, L]
    x1 = audio_data[:, 1:] - audio_data[:, :-1]
    x2 = x1[:, 1:] - x1[:, :-1]

    all_specs = list()
    for c_i in range(audio_data.shape[0]):
        all_specs.append(torch.stack([
            torch.from_numpy(wt(audio_data[c_i, 2:])).permute(1, 0),  # [L, n_mels]
            torch.from_numpy(wt(x1[c_i, 1:])).permute(1, 0),
            torch.from_numpy(wt(x2[c_i])).permute(1, 0)
        ]))  # [3, L, n_mels]

    all_specs = torch.stack(all_specs)  # [nvar, 3, L, n_mels]
    return all_specs

# ============================================================================
# MAIN NORMWEAR MODEL
# ============================================================================
class NormWear(nn.Module):
    """Masked Autoencoder with VisionTransformer backbone"""
    def __init__(self, img_size=(387,65), patch_size=(9,5), in_chans=3,
                 target_len=388, nvar=4, embed_dim=768, decoder_embed_dim=512,
                 depth=12, num_heads=12, decoder_depth=2, mlp_ratio=4.,
                 norm_layer=nn.LayerNorm, fuse_freq=2, is_pretrain=True,
                 mask_t_prob=0.6, mask_f_prob=0.5, mask_prob=0.8,
                 mask_scheme='random', use_cwt=True, attn_score=False,
                 comb_freq=False):
        super().__init__()

        self.attn_score = attn_score
        self.comb_freq = comb_freq

        if self.attn_score:
            self.attn_score_lst = []

        # MAE encoder specifics
        if use_cwt:
            self.patch_embed = PatchEmbed_new(img_size, patch_size, in_chans, embed_dim, stride=patch_size)
        else:
            self.patch_embed = PatchEmbed_ts(img_size[0], patch_size[0], embed_dim, stride=patch_size[0])

        num_patches = self.patch_embed.num_patches

        self.mask_t_prob = mask_t_prob
        self.mask_f_prob = mask_f_prob
        self.mask_scheme = mask_scheme
        self.use_cwt = use_cwt
        self.nvar = nvar

        if mask_scheme == 'random':
            self.mask_prob = mask_prob

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)

        self.encoder_blocks = nn.ModuleList([
            EncoderLayer(embed_dim=embed_dim, norm_layer=norm_layer,
                        num_heads=num_heads, mlp_ratio=mlp_ratio,
                        drop=0.1, nvar=nvar, fuse_frequency=fuse_freq,
                        curr_layer=i, no_fusion=False, mean_fuse=False)
            for i in range(depth)])

        self.norm = norm_layer(embed_dim)
        self.encoder_depth = depth

        if is_pretrain:
            # MAE decoder specifics
            self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
            self.target_len = target_len
            self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
            self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)

            self.decoder_blocks = nn.ModuleList([
                Block(dim=decoder_embed_dim, num_heads=8, mlp_ratio=mlp_ratio, norm_layer=norm_layer)
                for i in range(decoder_depth)])

            self.temporal_recon = nn.Linear(num_patches + 1, target_len)
            self.spatial_recon = Spatial_recon(nvar=nvar, embed_dim=decoder_embed_dim, inter_dim=embed_dim//2)
            self.decoder_norm = norm_layer(decoder_embed_dim)

            self.cosim = nn.CosineSimilarity(dim=-1, eps=1e-6)

            self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights."""
        # initialize pos_embed by sin-cos embedding
        if self.use_cwt:
            pos_embed = get_2d_sincos_pos_embed_flexible(self.pos_embed.shape[-1], self.patch_embed.patch_hw, cls_token=True)
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

            decoder_pos_embed = get_2d_sincos_pos_embed_flexible(self.decoder_pos_embed.shape[-1], self.patch_embed.patch_hw, cls_token=True)
            self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        else: # 1D series embedding
            pos_embed = get_1d_sincos_pos_embed_from_grid(self.pos_embed.shape[-1], np.arange(self.pos_embed.shape[-2], dtype=np.float32))
            self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

            decoder_pos_embed = get_1d_sincos_pos_embed_from_grid(self.decoder_pos_embed.shape[-1], np.arange(self.decoder_pos_embed.shape[-2], dtype=np.float32))
            self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def random_masking(self, x, mask_ratio):
        """Perform per-sample random masking by per-sample shuffling."""
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def random_masking_2d(self, x, mask_t_prob, mask_f_prob):
        """2D masking for CWT images."""
        N, L, D = x.shape  # batch, length, dim

        # number of patches along each axis
        T, F = 43, 13

        len_keep_t = int(T * (1 - mask_t_prob))
        len_keep_f = int(F * (1 - mask_f_prob))

        # noise for mask in time
        noise_t = torch.rand(N, T, device=x.device)
        ids_shuffle_t = torch.argsort(noise_t, dim=1)
        ids_restore_t = torch.argsort(ids_shuffle_t, dim=1)
        ids_keep_t = ids_shuffle_t[:, :len_keep_t]

        # noise mask in freq
        noise_f = torch.rand(N, F, device=x.device)
        ids_shuffle_f = torch.argsort(noise_f, dim=1)
        ids_restore_f = torch.argsort(ids_shuffle_f, dim=1)
        ids_keep_f = ids_shuffle_f[:, :len_keep_f]

        # generate the binary mask: 0 is keep, 1 is remove
        mask_f = torch.ones(N, F, device=x.device)
        mask_f[:, :len_keep_f] = 0
        mask_f = torch.gather(mask_f, dim=1, index=ids_restore_f).unsqueeze(1).repeat(1, T, 1)

        mask_t = torch.ones(N, T, device=x.device)
        mask_t[:, :len_keep_t] = 0
        mask_t = torch.gather(mask_t, dim=1, index=ids_restore_t).unsqueeze(1).repeat(1, F, 1).permute(0, 2, 1)
        mask = 1-(1-mask_t)*(1-mask_f)

        # get masked x
        id2res = torch.Tensor(list(range(N*T*F))).reshape(N, T, F).to(x.device)
        id2res = id2res + 999*mask
        id2res2 = torch.argsort(id2res.flatten(start_dim=1))
        ids_keep = id2res2.flatten(start_dim=1)[:, :len_keep_f*len_keep_t]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        ids_restore = torch.argsort(id2res2.flatten(start_dim=1))
        mask = mask.flatten(start_dim=1)

        return x_masked, mask, ids_restore

    def pos_adjust(self, new_img_size, device=torch.device('cpu')):
        """Adjust positional embeddings for different input sizes."""
        orig_size = (43, 13)
        _, _, h, w = self.patch_embed.get_output_shape(new_img_size, device=device)
        new_size = (h, w)

        pos_embed_checkpoint = self.pos_embed
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_extra_tokens = 1

        if orig_size != new_size:
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size[0], orig_size[1], embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size[0], new_size[1]), mode='bicubic', align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            return new_pos_embed
        return self.pos_embed

    def combine_freq_patch(self, x):
        """Combine frequency patches."""
        N, nvar, L, E = x.shape
        clss = x[:, :, :1, :]
        x = x[:, :, 1:, :].view(N, nvar, -1, 13, E)
        x = torch.sum(x, dim=3)
        return torch.cat((clss, x), dim=2)

    def forward_encoder(self, x):
        """Forward pass through encoder."""
        # embed patches
        x = self.patch_embed(x)
        # add pos embed w/o cls token
        x = x + self.pos_embed[:, 1:, :]

        # masking
        if self.mask_scheme == 'random':
             x, mask, ids_restore = self.random_masking(x, mask_ratio=self.mask_prob)
        else:
            x, mask, ids_restore = self.random_masking_2d(x, mask_t_prob=self.mask_t_prob, mask_f_prob=self.mask_f_prob)

        # append cls token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Encoder blocks
        for blk in self.encoder_blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask, ids_restore

    @torch.no_grad()
    def get_signal_embedding(self, x, hidden_out=False, device=torch.device('cpu')):
        """Get signal embeddings without masking."""
        N, nvar, ch, L, F_ = x.shape

        # embed patches
        x = self.patch_embed(torch.reshape(x, (N*nvar, ch, L, F_)))

        # add pos embed w/o cls token
        pos_embed = self.pos_adjust((L, F_), device=device)
        x = x + pos_embed[:, 1:, :]

        # append cls token
        cls_token = self.cls_token + pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Encoder blocks
        hiddens = list()
        for blk in self.encoder_blocks:
            blk.nvar = nvar
            x = blk(x)

            if hidden_out:
                BN, P, E = x.shape
                curr_hidden = torch.reshape(x, (BN//nvar, nvar, P, E))
                if self.comb_freq:
                    curr_hidden = self.combine_freq_patch(curr_hidden)
                hiddens.append(curr_hidden)

        # final transformation
        x = self.norm(x)
        BN, P, E = x.shape
        x = torch.reshape(x, (BN//nvar, nvar, P, E))

        # if combining the patches along frequency axis
        if self.comb_freq:
            x = self.combine_freq_patch(x)

        if hidden_out:
            return x, hiddens
        return x


class NormWearModel(nn.Module):
    """Self-contained NormWear model implementation."""
    def __init__(self, optimized_cwt=False, use_cwt=True, weight_path="", fs=65, nvar=4):
        super().__init__()

        self.optimized_cwt = optimized_cwt
        self.sampling_rate = fs
        self.nvar = nvar

        # construct encoder
        self.backbone = NormWear(img_size=(387,65), patch_size=(9,5), mask_scheme='random',
                                mask_prob=0.8, use_cwt=use_cwt, nvar=nvar, comb_freq=False)

        # load pretrained checkpoint
        if len(weight_path) > 0:
            try:
                ckpt = torch.load(weight_path, map_location=torch.device('cpu'), weights_only=False)
                # Accept both layouts: a wrapped checkpoint ({'model': state_dict}
                # or {'state_dict': ...}, as in some released files) and a bare
                # state_dict (the NormWear pretrain checkpoint is saved this way,
                # as an OrderedDict of param_name -> tensor with no wrapper key).
                if isinstance(ckpt, dict) and 'model' in ckpt:
                    stat_dict = ckpt['model']
                elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                    stat_dict = ckpt['state_dict']
                else:
                    stat_dict = ckpt
                self.backbone.load_state_dict(stat_dict)
                print("Model Checkpoint is successfully loaded!")
            except Exception as e:
                print(f"Error occur during loading checkpoint: {e}")

    def get_embedding(self, sample_data, sampling_rate=65, device=torch.device('cpu')):
        """Get embeddings from input data."""
        # data: [bn, nvar, L]
        if torch.is_tensor(sample_data):
            sample_data = sample_data.numpy()
        sample_data = sample_data.astype(np.float32)

        # resample if needed
        if sampling_rate != self.sampling_rate:
            if sampling_rate > 256:
                resampler = T.Resample(sampling_rate, self.sampling_rate)
                bn, nvar, L = sample_data.shape
                sample_data = resampler(sample_data.reshape(bn*nvar, L))
                _, new_L = sample_data.shape
                sample_data = sample_data.reshape(bn, nvar, new_L)

        if torch.is_tensor(sample_data):
            sample_data = sample_data.numpy()

        # calculate spectrogram
        spec = self.calc_cwt(sample_data, device=device).float()

        # forward
        out = self.backbone.get_signal_embedding(spec.to(device), hidden_out=False, device=device)
        signal_embeddings = out  # bn, nvar, P, E

        return signal_embeddings

    def calc_cwt(self, x, device=torch.device('cpu')):
        """Calculate CWT spectrogram."""
        # x: [bn, nvar, L] -> return: # bn, nvar, 3, L, n_scales
        bn, nvar, L = x.shape

        if self.optimized_cwt:
            if not torch.is_tensor(x):
                x = torch.from_numpy(x).to(device)
            cwt_res = cwt_wrap(x.reshape(bn*nvar, L), 0.1, 64)
            _, n_, new_L, n_scale = cwt_res.shape
            cwt_res = cwt_res.reshape(bn, nvar, n_, new_L, n_scale)
        else:
            cwt_res = torch.stack([spec_cwt(sample) for sample in x])
        return cwt_res

    def forward(self, x):
        pass


# ============================================================================
# NORMWEAR CLASSIFIER (benchmarking wrapper)
# ============================================================================

class NormWearClassificationHead(nn.Module):
    """Faithful port of the upstream NormWear classification head.

    From the NormWear repo (ClassificationHead):
        x = x[:, :, 0, :]   # select the cls_token over the patch dim
        x = self.flatten(x) # [bs, nvars * d_model]
        x = self.dropout(x)
        y = self.linear(x)

    Args:
        n_vars: number of variable (channel) groups produced by NormWear.
        d_model: per-token embedding dim (768 for NormWear).
        n_classes: output classes.
        head_dropout: dropout applied before the linear projection.
            0.1 is the upstream default; we use 0.0 for the linear-probe variant.
    """

    def __init__(self, n_vars, d_model, n_classes, head_dropout=0.1):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=1)
        self.dropout = nn.Dropout(head_dropout)
        self.linear = nn.Linear(n_vars * d_model, n_classes)

    def forward(self, x):
        # x: [bs, nvars, num_patch, d_model]
        x = x[:, :, 0, :]    # cls_token across patches -> [bs, nvars, d_model]
        x = self.flatten(x)  # -> [bs, nvars * d_model]
        x = self.dropout(x)
        return self.linear(x)


# nvar the NormWear checkpoint was pretrained with. It only sizes the
# (pretraining-only) spatial_recon head; the checkpoint's spatial_recon.conv2
# is [4, 384, 1], so the backbone MUST be constructed with nvar=4 for
# load_state_dict (strict) to succeed. The embedding path used at inference
# (get_embedding -> get_signal_embedding) derives nvar from the actual input
# tensor instead, so this does not constrain the dataset's channel count.
_NORMWEAR_CHECKPOINT_NVAR = 4


class NormWearClassifier(nn.Module):
    """Classifier wrapper for NormWear foundation model."""
    def __init__(self, weight_path, num_classes, num_channels=3, optimized_cwt=True, fs=65):
        super().__init__()

        self.num_channels = num_channels  # ACTUAL dataset channel count (head input)
        self.embedding_dim = 768  # NormWear per-token embedding dimension

        # Backbone is built with the checkpoint's nvar (4) so the pretrained
        # weights load cleanly. spatial_recon (sized by nvar) is a pretraining
        # reconstruction head and is unused by get_embedding(), so this has no
        # effect on the downstream channel count.
        self.normwear = NormWearModel(
            weight_path=weight_path,
            optimized_cwt=optimized_cwt,
            use_cwt=True,
            fs=fs,  # Default sampling rate for NormWear
            nvar=_NORMWEAR_CHECKPOINT_NVAR,
        )

        # Upstream-faithful classification head: cls_token + flatten + dropout
        # + linear over (nvars * d_model). n_vars MUST be the real dataset
        # channel count — get_embedding() emits [batch, num_channels, patches, 768].
        self.classifier = NormWearClassificationHead(
            n_vars=num_channels,
            d_model=self.embedding_dim,
            n_classes=num_classes,
            head_dropout=0.1,
        )

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.normwear.to(self.device)

    def forward(self, x):
        """Forward pass through NormWear + classifier."""
        # Get embeddings (input on CPU for NormWear)
        embeddings = self.normwear.get_embedding(
            x.cpu(),
            sampling_rate=50,
            device=self.device
        )
        # embeddings: [batch, channels, patches, embedding_dim]

        # Move to same device as classifier
        embeddings = embeddings.to(next(self.classifier.parameters()).device)

        # Classify
        output = self.classifier(embeddings)
        return output

