"""
OpenVLA inference server for ROSMASTER X3 navigation.
Run: python3 server.py --openvla_path /path/to/model
"""
import json, logging, traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import draccus, torch, uvicorn
import json_numpy; json_numpy.patch()
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor


def get_prompt(instruction: str) -> str:
    return (f'In: What action should the robot take to '
            f'{instruction.lower()}?\nOut:')


class OpenVLAServer:
    def __init__(self, openvla_path: Union[str, Path],
                 attn_implementation: Optional[str] = 'flash_attention_2'):
        self.openvla_path = openvla_path
        self.device = (torch.device('cuda:0')
                       if torch.cuda.is_available()
                       else torch.device('cpu'))
        print(f'Loading from {openvla_path} on {self.device}...')

        self.processor = AutoProcessor.from_pretrained(
            openvla_path, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            openvla_path,
            attn_implementation=attn_implementation,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)

        stats = Path(openvla_path) / 'dataset_statistics.json'
        if stats.exists():
            with open(stats) as f:
                self.vla.norm_stats = json.load(f)
            print(f'Norm stats loaded: {list(self.vla.norm_stats.keys())}')
        else:
            print('WARNING: no dataset_statistics.json found!')
        print('Server ready.')

    def predict_action(self, payload: Dict[str, Any]) -> JSONResponse:
        try:
            prompt = get_prompt(payload['instruction'])
            inputs = self.processor(
                prompt,
                Image.fromarray(payload['image']).convert('RGB'),
            ).to(self.device, dtype=torch.bfloat16)
            action = self.vla.predict_action(
                **inputs,
                unnorm_key=payload.get('unnorm_key'),
                do_sample=False,
            )
            return JSONResponse(action)
        except Exception:
            logging.error(traceback.format_exc())
            return JSONResponse({'error': 'inference failed'}, status_code=500)

    def run(self, host='0.0.0.0', port=8000):
        app = FastAPI()
        app.post('/act')(self.predict_action)

        @app.get('/health')
        def health():
            return {'status': 'ok', 'device': str(self.device)}

        uvicorn.run(app, host=host, port=port)


@dataclass
class Config:
    openvla_path: Union[str, Path] = 'openvla/openvla-7b'
    host: str = '0.0.0.0'
    port: int = 8000


@draccus.wrap()
def main(cfg: Config):
    OpenVLAServer(cfg.openvla_path).run(cfg.host, cfg.port)


if __name__ == '__main__':
    main()
