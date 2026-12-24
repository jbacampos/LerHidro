# LerHidro

Programa Python para **leitura automática de hidrômetros analógicos a partir de fotografias**.

A abordagem atual usa o modelo YOLOv8 `best.pt` (do projeto **Beni4/Rwanda Water Meter Reading**) em um pipeline de dois estágios:

1. Detecta a **janela dos roletes** (`window`) na fotografia completa — escolhendo a de **maior confiança**; sem janela, usa a melhor caixa `meter` como fallback (nova busca dentro do recorte do medidor);
2. Recorta a região preliminar, estima a **inclinação** pelos centros dos dígitos e aplica **rotação rígida** (sem perspectiva quando a evidência é insuficiente, para não deformar os algarismos);
3. Recorta justo a janela corrigida, roda o modelo novamente e **pós-filtra** os dígitos por critérios geométricos (duplicidade/IoU, alinhamento, tamanho relativo, fragmentos de borda) — nunca só por confiança;
4. Ordena os dígitos selecionados da esquerda para a direita e produz apenas a **`leitura_detectada_bruta`** (ainda não é leitura validada do hidrômetro).

O identificador do hidrômetro é obtido pela leitura do **código de barras do selo** (pyzbar/zbar), tentando três variantes da imagem (original, cinza e CLAHE).

---

## Estado atual (Fases 0 + 1A)

A **Fase 0** torna o experimento original reproduzível e robusto na entrada/saída, **sem alterar o modelo**: leitura via Pillow (caminhos Unicode), normalização **EXIF**, validações com código de saída 2, CLI com `argparse` e JSON completo.

A **Fase 1A (geometria e robustez da detecção)** acrescenta, ainda **sem OCR** e **sem treinar/alterar o modelo**:

- Seleção da `window` de **maior confiança** + **fallback `meter`** (com aviso explícito; sem ambos, nenhuma leitura é válida);
- **Correção de inclinação** por rotação rígida a partir dos centros dos dígitos; retificação de perspectiva **não** aplicada quando a evidência é insuficiente (registrado no JSON);
- Recorte preliminar (margem 10%) → recorte final justo (`window` corrigida −2%);
- **Pós-filtro geométrico** de dígitos com motivos registrados em `detecoes_descartadas` (nunca descarte só por baixa confiança);
- JSON separando **brutas / selecionadas / descartadas** e o campo **`leitura_detectada_bruta`** (a Fase 1A não completa roletes ausentes nem interpreta transições);
- Imagens de inspeção `01`–`05` (foto normalizada, janela na foto, recorte preliminar, recorte corrigido, recorte final anotado). A fotografia de alta resolução (EXIF 6) e a de baixa (sem EXIF) são processadas corretamente.

## Instalação

Pré-requisitos: Python 3.15 (testado em 3.15.3, Windows) e o arquivo `best.pt` na raiz do projeto.

```powershell
python -m venv D:\Venvs\LerHidro
D:\Venvs\LerHidro\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Linux/macOS:** além do `requirements.txt`, o `pyzbar` exige a biblioteca de sistema `libzbar0` (ex.: `sudo apt install libzbar0`). No Windows, o wheel do `pyzbar` já embute `libzbar-64.dll`.

As versões em `requirements.txt` são os pins exatos do ambiente de desenvolvimento (`ultralytics 8.4.254`, `torch 2.16.0`, `opencv-python 5.1.0.95`, `pyzbar 0.1.9`, `pillow 13.0.0`, `numpy 2.5.5`).

## Execução

```powershell
python teste.py --imagem "Hidrômetro_alta_res.jpg"
python teste.py --imagem "Hidrômetro_baixa_res.jpg" --modelo best.pt --saida saida
```

Opções:

| Opção | Padrão | Descrição |
|---|---|---|
| `--imagem` | *(obrigatória)* | Caminho da fotografia do hidrômetro |
| `--modelo` | `best.pt` | Caminho do modelo YOLO |
| `--saida` | `saida` | Diretório de saída (JSON + imagens anotadas) |
| `--conf-inicial` | `0.25` | Confiança mínima da detecção inicial |
| `--conf-recorte` | `0.20` | Confiança mínima no recorte da janela |

Saídas por imagem (em `--saida`):

- `<nome>_resultado.json` — identificação (barcode), `leitura_detectada_bruta`, dígitos selecionados, **detecções brutas / selecionadas / descartadas (com motivo)**, seleção da janela/fallback, geometria (ângulo, perspectiva) e avisos;
- `<nome>_01_foto_normalizada.jpg` — fotografia após normalização EXIF;
- `<nome>_02_janela_detectada.jpg` — fotografia com todas as detecções iniciais;
- `<nome>_03_recorte_preliminar.jpg` — recorte antes da correção;
- `<nome>_04_recorte_corrigido.jpg` — recorte após a rotação rígida;
- `<nome>_05_recorte_final_anotado.jpg` — recorte final com selecionadas (verde) e descartadas (vermelho);
- `<nome>_deteccao.jpg` / `<nome>_recorte_window.jpg` — compatibilidade com a Fase 0.

## Modelo `best.pt`

| Campo | Valor |
|---|---|
| Arquivo | `best.pt` (6.246.890 bytes) — **não versionado no Git** (ignorado por `*.pt`) |
| SHA-256 | `736cff5bc56c3bc7b09ac214c12d01ec206135702da139a41a44035da1025cca` |
| Proveniência | Projeto **Beni4/Rwanda Water Meter Reading** (modelo obtido externamente) |
| Arquitetura | YOLOv8n de detecção (`detect`), pré-treinado de `yolov8n.pt` |
| Treinamento registrado | ultralytics 8.4.51, 15/06/2026, run `mixed_baseline_640` |
| Classes | `0 meter`, `1 window`, `2 '0'` … `11 '9'` |
| Licença declarada (embutida nos metadados do arquivo) | **AGPL-3.0** (licença do ultralytics) — **atenção**: avalie implicações para uso comercial/fechado antes de redistribuir |

> Segurança: arquivos `.pt` do PyTorch são pickles — carregá-los executa código. Trate o `best.pt` como código de terceiros: confirme a origem e o SHA-256 acima antes de executar em ambientes sensíveis.

Ao executar, o programa calcula o SHA-256 do modelo e registra no JSON se ele confere com o esperado (`modelo_sha256_confere`).
