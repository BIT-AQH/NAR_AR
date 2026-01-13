import torch
import numpy as np
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens


class LLaDAGenerate:
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if self.tokenizer.padding_side != 'left':
            self.tokenizer.padding_side = 'left'

        # The token id of [MASK] is 126336.
        self.mask_id = 126336
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        assert self.tokenizer.pad_token_id != self.mask_id, "Padding ID cannot be the same as Mask ID."

    @torch.no_grad()
    def generate(self, prompts, steps=128, gen_length=128, block_length=128, temperature=0.,
                 cfg_scale=0., remasking='low_confidence', logits_eos_inf=False, confidence_eos_eot_inf=False):
        """
        Args:
            prompts: A string or a list of strings.
            steps: Sampling steps, less than or equal to gen_length.
            gen_length: Generated answer length.
            block_length: Block length. If less than gen_length, it means using semi_autoregressive remasking.
            temperature: Categorical distribution sampling temperature.
            cfg_scale: Unsupervised classifier-free guidance scale.
            remasking: Remasking strategy. 'low_confidence' or 'random'.
            logits_eos_inf: Whether to set the logits of EOS token to -inf.
            confidence_eos_eot_inf: Whether to set the confidence of EOS and EoT token to -inf.
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        messages = [{"role": "user", "content": prompt} for prompt in prompts]
        prompts_with_template = [self.tokenizer.apply_chat_template([message], add_generation_prompt=True, tokenize=False) for message in messages]

        encoded_outputs = self.tokenizer(
            prompts_with_template,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt"
        )
        input_ids = encoded_outputs['input_ids'].to(self.device)
        attention_mask = encoded_outputs['attention_mask'].to(self.device)

        x = torch.full((input_ids.shape[0], input_ids.shape[1] + gen_length), self.mask_id, dtype=torch.long).to(self.device)
        x[:, :input_ids.shape[1]] = input_ids.clone()

        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, torch.ones((input_ids.shape[0], gen_length), dtype=attention_mask.dtype, device=self.device)], dim=-1)

        prompt_index = (x != self.mask_id)

        assert gen_length % block_length == 0
        num_blocks = gen_length // block_length

        assert steps % num_blocks == 0
        steps_per_block = steps // num_blocks

        for num_block in range(num_blocks):
            block_start_index = input_ids.shape[1] + num_block * block_length
            block_end_index = input_ids.shape[1] + (num_block + 1) * block_length
            block_mask_index = (x[:, block_start_index:block_end_index] == self.mask_id)
            num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

            for i in range(steps_per_block):
                mask_index = (x == self.mask_id)
                if cfg_scale > 0.:
                    un_x = x.clone()
                    un_x[prompt_index] = self.mask_id
                    x_ = torch.cat([x, un_x], dim=0)
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0) if attention_mask is not None else None
                    logits = self.model(x_, attention_mask=attention_mask_).logits
                    logits, un_logits = torch.chunk(logits, 2, dim=0)
                    logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
                else:
                    logits = self.model(x, attention_mask=attention_mask).logits

                if logits_eos_inf:
                    logits[:, :, 126081] = -torch.inf

                logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
                x0 = torch.argmax(logits_with_noise, dim=-1)

                if confidence_eos_eot_inf:
                    logits_with_noise[:, :, 126081] = -torch.inf
                    logits_with_noise[:, :, 126348] = -torch.inf

                if remasking == 'low_confidence':
                    p = F.softmax(logits, dim=-1)
                    x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
                elif remasking == 'random':
                    x0_p = torch.rand_like(x0, dtype=torch.float)
                else:
                    raise NotImplementedError(remasking)

                x0_p[:, block_end_index:] = -np.inf

                x0 = torch.where(mask_index, x0, x)
                confidence = torch.where(mask_index, x0_p, -np.inf)

                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(confidence.shape[0]):
                    k = min(num_transfer_tokens[j, i], (confidence[j] > -np.inf).sum())
                    if k > 0:
                        _, select_index = torch.topk(confidence[j], k=k)
                        transfer_index[j, select_index] = True
                x[transfer_index] = x0[transfer_index]

        output_ids = x[:, input_ids.shape[1]:]
        output = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        return output


def main():
    model_path = 'GSAI-ML/LLaDA-8B-Instruct'
    generator = LLaDAGenerate(model_path=model_path)

    prompts = [ "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?",
             "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages?",
             "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm?"]

    outputs = generator.generate(prompts, steps=128, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence')
    for i, o in enumerate(outputs):
        print(f"Prompt: {prompts[i]}")
        print(f"Output: {o}")
        print('-' * 50)

if __name__ == '__main__':
    main()