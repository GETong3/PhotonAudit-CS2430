# PhotonAudit results

Rebuild the tables with `python -m audit all --out build`.

## Table 1. Protected Llama products

Relative change in perplexity over 57,600 targets per arm.

| Projections replaced | Llama-1B | Llama-8B |
| --- | ---: | ---: |
| Continuation only | +0.106% | +0.357% |
| Prefix and continuation | +4.772% | +0.457% |

## Table 2. Weight reads in a 32B layer

Projections and SiLU in microseconds. The read floor uses one-token H200 profiles.

| Tokens | GPU | Split | Floor | GPU / floor |
| --- | ---: | ---: | ---: | ---: |
| 1 | 140.1 | 47.5 | 134.6 | 1.04× |
| 256 | 215.6 | 94.5 | 143.5 | 1.50× |
| 2,048 | 1,292.7 | 600.4 | 600.4 | 2.15× |

## Table 3. 32B AgentX on H200 with 32 clients

Time to first token and rate cover 128 requests and 85,108 output tokens. The queue mean includes one warm-up request.

| Policy | Queue (s) | TTFT (s) | Tokens/s |
| --- | ---: | ---: | ---: |
| GPU only | 586.3 | 608.2 | 28.36 |
| All projections external | 458.5 | 474.4 | 36.09 |
| Split | 461.1 | 477.0 | 35.93 |
| By chunk size | 458.2 | 474.1 | 36.11 |
| Heads | 229.0 | 233.9 | 70.56 |
| Heads, 1 ns | 185.0 | 187.8 | 86.55 |
