r"""LerHidro — leitura automática de hidrômetros analógicos (Fase 1A).

Geometria e robustez da detecção (sem OCR novo e sem alterar o modelo):
1. abre a foto com Pillow e normaliza a orientação EXIF;
2. detecta na imagem inteira e seleciona a janela (``window``) de maior
   confiança; se nenhuma, usa a melhor caixa ``meter`` como fallback
   (recorte do medidor + nova busca da janela dentro dele);
3. recorta a região preliminar e estima a inclinação pelos centros dos
   dígitos detectados; aplica rotação rígida (sem perspectiva quando a
   evidência é insuficiente para não deformar os algarismos);
4. recorta justo a janela corrigida, roda o YOLO de novo e pós-filtra os
   dígitos por critérios geométricos (duplicidade por IoU, alinhamento,
   altura/largura relativas e fragmentos de borda), registrando descartes;
5. grava JSON completo (brutas/selecionadas/descartadas) e as imagens
   intermediárias 01–05 para inspeção.

A leitura produzida é apenas ``leitura_detectada_bruta``: ainda não é uma
leitura validada do hidrômetro.

Uso:
    python teste.py --imagem "Hidrômetro_alta_res.jpg"
    python teste.py --imagem foto.jpg --modelo best.pt --saida saida/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from pyzbar.pyzbar import decode as zbar_decode
from ultralytics import YOLO

CONF_DETECCAO_INICIAL = 0.25
CONF_DETECCAO_RECORTE = 0.20
MARGEM_RECORTE = 0.10
SHA256_MODELO_ESPERADO = "736cff5bc56c3bc7b09ac214c12d01ec206135702da139a41a44035da1025cca"

# --- Fase 1A: geometria ----------------------------------------------------
# Recorte final justo: inseto (margem negativa) pequeno e conservador sobre
# a caixa 'window' já corrigida. A caixa do modelo inclui moldura; 2% remove
# parte dela sem encostar nos algarismos. (10% herdado servia ao Passo 1.)
INSERCAO_RECORTE_FINAL = -0.02
# Ângulo máximo plausível de inclinação; acima disso, a estimativa é rejeitada.
ANGULO_MAXIMO_CORRECAO = 45.0
# Ângulo mínimo para aplicar rotação (abaixo disso, ruído de estimativa).
ANGULO_MINIMO_CORRECAO = 0.5
# Se a dispersão das alturas for maior que isto, não há evidência suficiente
# de retificação de perspectiva (não distorce).
DISPERSAO_ALTURA_PERSPECTIVA = 0.35
IOU_DUPLICADO = 0.50
# Tolerância de alinhamento: desvio vertical (centro y) > 35% da altura
# mediana do dígito => claramente fora da linha dos roletes.
TOLERANCIA_ALINHAMENTO = 0.35
# Altura/largura relativas aceitáveis frente à mediana (0.5x–1.8x).
RAZAO_TAMANHO_MIN = 0.50
RAZAO_TAMANHO_MAX = 1.80
# Fragmento de borda: caixa cortada (toca a borda) e altura < 60% da mediana.
FRAGMENTO_ALTURA_RELATIVA = 0.60
# --------------------------------------------------------------------------
# Entrada: validação e leitura robusta de imagens
# --------------------------------------------------------------------------

def validar_arquivo_existe(caminho: Path, tipo: str) -> None:
    """Garante que o caminho existe e é um arquivo (erro claro, sem traceback)."""
    if not caminho.exists():
        raise FileNotFoundError(f"{tipo} não encontrado: {caminho}")
    if not caminho.is_file():
        raise ValueError(f"{tipo} não é um arquivo: {caminho}")


def ler_imagem_bgr(caminho: Path) -> tuple[np.ndarray, int | None]:
    """Abre com Pillow, normaliza o EXIF e retorna (imagem BGR, orientacao)."""
    try:
        with Image.open(caminho) as aberta:
            orientacao = aberta.getexif().get(274)
            orientada = ImageOps.exif_transpose(aberta)
            pil = orientada.convert("RGB").copy()
    except (OSError, ValueError) as exc:
        raise ValueError(f"Não foi possível abrir a imagem '{caminho}': {exc}") from exc
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return bgr, orientacao


def salvar_imagem_unicode(caminho: Path, imagem: np.ndarray) -> bool:
    """Salva JPEG via buffer (cv2.imwrite falha com caminhos Unicode)."""
    ok, buffer = cv2.imencode(".jpg", imagem)
    if not ok:
        return False
    caminho.write_bytes(buffer.tobytes())
    return True


def sha256_arquivo(caminho: Path) -> str:
    """Calcula o SHA-256 do arquivo em blocos de 1 MiB."""
    digest = hashlib.sha256()
    with caminho.open("rb") as fh:
        for bloco in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(bloco)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Código de barras do selo (mesma estratégia do experimento original)
# --------------------------------------------------------------------------

def ler_codigo_barras(img: np.ndarray) -> dict[str, Any]:
    """Tenta decodificar o código de barras em original, cinza e CLAHE."""
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cinza)
    for nome_variante, tentativa in (("original", img), ("cinza", cinza), ("clahe", clahe)):
        try:
            codigos = zbar_decode(tentativa)
        except Exception as exc:
            return {"id_hidrometro": "Não detectado", "detectado": False,
                    "variante": None, "tipo": None, "valor_bruto": None,
                    "erro": f"{type(exc).__name__}: {exc}"}
        if codigos:
            codigo = codigos[0]
            valor = codigo.data.decode("utf-8", errors="replace")
            return {"id_hidrometro": valor, "detectado": True,
                    "variante": nome_variante,
                    "tipo": str(getattr(codigo, "type", "") or "") or None,
                    "valor_bruto": valor, "erro": None}
    return {"id_hidrometro": "Não detectado", "detectado": False, "variante": None,
            "tipo": None, "valor_bruto": None, "erro": None}
# --------------------------------------------------------------------------
# Detecções YOLO: janela, recorte e dígitos
# --------------------------------------------------------------------------

def boxes_como_dicts(modelo: YOLO, resultado: Any) -> list[dict[str, Any]]:
    """Converte as caixas de um resultado em dicionários serializáveis."""
    caixas: list[dict[str, Any]] = []
    for box in resultado.boxes:
        classe_id = int(box.cls[0])
        caixas.append({
            "classe_id": classe_id,
            "classe": str(modelo.names[classe_id]),
            "confianca": float(box.conf[0]),
            "bbox_xyxy": [float(v) for v in box.xyxy[0].tolist()],
        })
    return caixas


def extrair_recorte_janela(img: np.ndarray,
                           window_xyxy: list[float],
                           margem: float = MARGEM_RECORTE) -> np.ndarray:
    """Recorta uma região com margem relativa, limitada à imagem."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in window_xyxy)
    pad_x = int((x2 - x1) * margem)
    pad_y = int((y2 - y1) * margem)
    return img[max(0, y1 - pad_y):min(h, y2 + pad_y),
               max(0, x1 - pad_x):min(w, x2 + pad_x)]


def _centro(box_xyxy: list[float]) -> tuple[float, float]:
    return ((box_xyxy[0] + box_xyxy[2]) / 2.0, (box_xyxy[1] + box_xyxy[3]) / 2.0)


def _altura(box_xyxy: list[float]) -> float:
    return max(0.0, box_xyxy[3] - box_xyxy[1])


def _largura(box_xyxy: list[float]) -> float:
    return max(0.0, box_xyxy[2] - box_xyxy[0])


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    uniao = area_a + area_b - inter
    return inter / uniao if uniao > 0 else 0.0


def _eh_digito(caixa: dict[str, Any]) -> bool:
    return caixa["classe"].isdigit()


def selecionar_janela(caixas: list[dict[str, Any]]) -> dict[str, Any]:
    """Seleciona a caixa de referência: window c/ maior conf, fallback meter."""
    janelas = [c for c in caixas if c["classe"] == "window"]
    if janelas:
        escolhida = max(janelas, key=lambda c: c["confianca"])
        return {"fonte": "window", "caixa": escolhida, "fallback_usado": False,
                "motivo": "window de maior confiança entre as detecções"}
    metros = [c for c in caixas if c["classe"] == "meter"]
    if metros:
        escolhida = max(metros, key=lambda c: c["confianca"])
        return {"fonte": "meter", "caixa": escolhida, "fallback_usado": True,
                "motivo": "nenhuma 'window'; fallback para 'meter' de maior confiança"}
    return {"fonte": None, "caixa": None, "fallback_usado": False,
            "motivo": "nenhuma detecção 'window' nem 'meter'"}


def estimar_inclinacao_e_perspectiva(digitos: list[dict[str, Any]]) -> dict[str, Any]:
    """Estima inclinação (centros dos dígitos) e evidência de perspectiva.

    A inclinação é o ângulo da reta de mínimos quadrados (centro_y × centro_x).
    A perspectiva só teria evidência suficiente se as alturas variassem de
    forma suave e consistente; com poucas caixas/dispersão alta, rejeita-se
    — nenhuma deformação é aplicada sem evidência confiável.
    """
    info: dict[str, Any] = {"angulo_graus": None, "metodo": "centros_dos_digitos",
                            "n_digitos_usados": 0, "perspectiva_aplicada": False,
                            "perspectiva_motivo": ""}
    if len(digitos) < 2:
        info["perspectiva_motivo"] = "caixas de dígitos insuficientes"
        return info
    centros = np.array([_centro(d["bbox_xyxy"]) for d in digitos], dtype=float)
    alturas = np.array([_altura(d["bbox_xyxy"]) for d in digitos], dtype=float)
    info["n_digitos_usados"] = int(len(digitos))
    if np.ptp(centros[:, 0]) > 0:
        inclinacao, _intercepto = np.polyfit(centros[:, 0], centros[:, 1], 1)
        angulo = float(np.degrees(np.arctan(inclinacao)))
        if abs(angulo) <= ANGULO_MAXIMO_CORRECAO:
            info["angulo_graus"] = angulo
    alturas_validas = alturas[alturas > 0]
    if len(alturas_validas) >= 3 and float(np.median(alturas_validas)) > 0:
        dispersao = float(np.std(alturas_validas) / np.median(alturas_validas))
        info["dispersao_alturas_relativa"] = dispersao
        if dispersao <= DISPERSAO_ALTURA_PERSPECTIVA:
            info["perspectiva_motivo"] = ("evidência insuficiente para retificação "
                                          "de perspectiva sem risco de deformação")
        else:
            info["perspectiva_motivo"] = ("dispersão de alturas alta; sem evidência "
                                          "limpa de plano — perspectiva não aplicada")
    else:
        info["perspectiva_motivo"] = "alturas insuficientes para avaliar perspectiva"
    return info


def rodar_recorte(img: np.ndarray, angulo_graus: float | None) -> np.ndarray:
    """Aplica rotação rígida (preserva proporções) em torno do centro."""
    if angulo_graus is None or abs(angulo_graus) < ANGULO_MINIMO_CORRECAO:
        return img.copy()
    h, w = img.shape[:2]
    centro = (w / 2.0, h / 2.0)
    matriz = cv2.getRotationMatrix2D(centro, float(angulo_graus), 1.0)
    return cv2.warpAffine(img, matriz, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def pos_filtrar_digitos(caixas: list[dict[str, Any]]) -> dict[str, Any]:
    """Pós-filtra SOMENTE dígitos por critérios geométricos (nunca por conf isolada).

    Critérios, nesta ordem:
    1. duplicidade: IoU >= 0.50 com caixa já mantida (mantém a de maior conf);
    2. tamanho relativo: altura e largura entre 0.5–1.8× a mediana dos demais;
    3. alinhamento: desvio do centro y > 35% da altura mediana;
    4. fragmento de borda: toca a borda do recorte e altura < 60% da mediana.
    Retorna selecionadas (ordenadas por centro x), descartadas com motivo
    e as não-dígito brutas (meter/window) sem alteração.
    """
    brutas = list(caixas)
    nao_digitos = [c for c in brutas if not _eh_digito(c)]
    digitos = [c for c in brutas if _eh_digito(c)]
    if not digitos:
        return {"selecionadas": [], "descartadas": [],
                "nao_digitos_brutos": nao_digitos}

    alturas = np.array([_altura(d["bbox_xyxy"]) for d in digitos], dtype=float)
    larguras = np.array([_largura(d["bbox_xyxy"]) for d in digitos], dtype=float)
    altura_med = float(np.median(alturas)) if len(alturas) else 0.0
    largura_med = float(np.median(larguras)) if len(larguras) else 0.0
    centros_y = np.array([_centro(d["bbox_xyxy"])[1] for d in digitos], dtype=float)
    centro_y_med = float(np.median(centros_y)) if len(centros_y) else 0.0

    limites = [d["bbox_xyxy"] for d in nao_digitos]
    if limites:
        limite_x = max(b[2] for b in limites)
        limite_y = max(b[3] for b in limites)
    else:
        limite_x = max((d["bbox_xyxy"][2] for d in digitos), default=0.0)
        limite_y = max((d["bbox_xyxy"][3] for d in digitos), default=0.0)
    tol_borda = max(2.0, 0.02 * max(limite_x, limite_y, 1.0))

    # 1) duplicidade (mantém a de maior confiança no par)
    mantidos: list[dict[str, Any]] = []
    descartadas: list[dict[str, Any]] = []
    for d in sorted(digitos, key=lambda c: c["confianca"], reverse=True):
        duplicada = False
        for m in mantidos:
            if _iou(d["bbox_xyxy"], m["bbox_xyxy"]) >= IOU_DUPLICADO:
                descartadas.append({**d, "motivo_descarte": "duplicada (IoU>=0.50)",
                                    "criterio": "duplicidade_iou"})
                duplicada = True
                break
        if not duplicada:
            mantidos.append(d)

    # 2–4) critérios geométricos por caixa
    selecionadas: list[dict[str, Any]] = []
    for d in mantidos:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        alt, lar = _altura(d["bbox_xyxy"]), _largura(d["bbox_xyxy"])
        cy = _centro(d["bbox_xyxy"])[1]
        motivo = None
        criterio = None
        if altura_med > 0 and largura_med > 0:
            if not (RAZAO_TAMANHO_MIN * altura_med <= alt <= RAZAO_TAMANHO_MAX * altura_med
                    and RAZAO_TAMANHO_MIN * largura_med <= lar <= RAZAO_TAMANHO_MAX * largura_med):
                motivo = (f"tamanho relativo fora de "
                          f"[{RAZAO_TAMANHO_MIN}–{RAZAO_TAMANHO_MAX}]× mediana "
                          f"(alt={alt:.1f} vs med={altura_med:.1f}; "
                          f"lar={lar:.1f} vs med={largura_med:.1f})")
                criterio = "tamanho_relativo"
        if motivo is None and altura_med > 0:
            if abs(cy - centro_y_med) > TOLERANCIA_ALINHAMENTO * altura_med:
                motivo = (f"fora do alinhamento dos roletes "
                          f"(centro_y={cy:.1f} vs mediana={centro_y_med:.1f})")
                criterio = "alinhamento"
        if motivo is None and altura_med > 0:
            toca_borda = (x1 <= tol_borda or y1 <= tol_borda
                          or x2 >= limite_x - tol_borda or y2 >= limite_y - tol_borda)
            if toca_borda and alt < FRAGMENTO_ALTURA_RELATIVA * altura_med:
                motivo = "fragmento de borda (toca a margem e altura reduzida)"
                criterio = "fragmento_borda"
        if motivo:
            descartadas.append({**d, "motivo_descarte": motivo, "criterio": criterio})
        else:
            selecionadas.append(d)

    selecionadas.sort(key=lambda c: _centro(c["bbox_xyxy"])[0])
    return {"selecionadas": selecionadas, "descartadas": descartadas,
            "nao_digitos_brutos": nao_digitos,
            "mediana_altura": altura_med, "mediana_largura": largura_med,
            "mediana_centro_y": centro_y_med}


def montar_leitura(caixas_digitos: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Ordena os dígitos selecionados da esquerda para a direita (centro x)."""
    ordenados = sorted(caixas_digitos, key=lambda c: _centro(c["bbox_xyxy"])[0])
    leitura = "".join(c["classe"] for c in ordenados)
    return leitura, ordenados


def _detectar(modelo: YOLO, imagem: np.ndarray, conf: float) -> tuple[Any, list[dict[str, Any]]]:
    if imagem is None or getattr(imagem, "size", 0) == 0:
        return None, []
    res = modelo(imagem, conf=conf)[0]
    return res, boxes_como_dicts(modelo, res)


def processar_imagem(modelo: YOLO, img: np.ndarray,
                     conf_inicial: float, conf_recorte: float) -> dict[str, Any]:
    """Pipeline Fase 1A sobre a imagem (BGR, já orientada pelo EXIF).

    Etapas: detecção inicial → seleção da janela (maior confiança; fallback
    ``meter`` com nova busca no recorte do medidor) → recorte preliminar →
    estimativa de inclinação → rotação rígida → recorte justo da janela →
    detecção final no recorte corrigido → pós-filtro geométrico.
    """
    res_inicial, caixas_iniciais = _detectar(modelo, img, conf_inicial)
    selecao = selecionar_janela(caixas_iniciais)
    window_box = selecao["caixa"] if selecao["fonte"] == "window" else None
    meter_box = selecao["caixa"] if selecao["fonte"] == "meter" else None

    recorte_preliminar = None
    recorte_corrigido = None
    geometria: dict[str, Any] = {"angulo_graus": None, "metodo": "centros_dos_digitos",
                                 "n_digitos_usados": 0, "perspectiva_aplicada": False,
                                 "perspectiva_motivo": "não avaliada"}
    caixas_recorte: list[dict[str, Any]] = []
    digitos_brutos: list[dict[str, Any]] = []
    caixas_pre: list[dict[str, Any]] = []
    janela_final_box = None
    resultado_recorte = None
    leitura_valida_localizada = False

    if selecao["fonte"] is not None:
        # Região de busca: janela (window) ou o medidor inteiro (fallback).
        base_box = selecao["caixa"]["bbox_xyxy"]
        if selecao["fonte"] == "meter":
            # Fallback em duas camadas: recorta o medidor e tenta achar a
            # janela dentro dele antes de deskew/recorte final.
            recorte_meter = extrair_recorte_janela(img, base_box, margem=0.0)
            _res_meter, caixas_meter = _detectar(modelo, recorte_meter, conf_recorte)
            sel_meter = selecionar_janela(caixas_meter)
            if sel_meter["fonte"] == "window":
                window_box = sel_meter["caixa"]
                base_box = window_box["bbox_xyxy"]
            else:
                # Sem janela: usa o recorte do medidor como região preliminar.
                recorte_preliminar = recorte_meter
        if recorte_preliminar is None:
            recorte_preliminar = extrair_recorte_janela(img, base_box,
                                                        margem=MARGEM_RECORTE)

        # Inclinação estimada nos dígitos do recorte preliminar.
        _res_pre, caixas_pre = _detectar(modelo, recorte_preliminar, conf_recorte)
        digitos_pre = [c for c in caixas_pre if _eh_digito(c)]
        geometria = estimar_inclinacao_e_perspectiva(digitos_pre)
        recorte_rotacionado = rodar_recorte(recorte_preliminar,
                                            geometria.get("angulo_graus"))

        # Recorte final justo sobre a janela (após rotação, a caixa window é
        # reestimada no recorte rotacionado; sem janela, usa o recorte inteiro).
        _res_rot, caixas_rot = _detectar(modelo, recorte_rotacionado, conf_recorte)
        sel_rot = selecionar_janela(caixas_rot)
        if sel_rot["fonte"] == "window":
            janela_final_box = sel_rot["caixa"]
            recorte_corrigido = extrair_recorte_janela(recorte_rotacionado,
                                                       sel_rot["caixa"]["bbox_xyxy"],
                                                       margem=INSERCAO_RECORTE_FINAL)
        else:
            recorte_corrigido = recorte_rotacionado

        resultado_recorte, caixas_final = _detectar(modelo, recorte_corrigido, conf_recorte)
        caixas_recorte = caixas_final
        digitos_brutos = [c for c in caixas_final if _eh_digito(c)]
        leitura_valida_localizada = True

    pos = pos_filtrar_digitos(caixas_recorte)
    digitos_selecionados = pos["selecionadas"] if leitura_valida_localizada else []
    leitura_bruta, digitos_ordenados = montar_leitura(digitos_selecionados)

    return {
        "selecao_janela": selecao,
        "window_box": window_box,
        "meter_box": meter_box,
        "fallback_usado": bool(selecao.get("fallback_usado")),
        "janela_localizada": leitura_valida_localizada,
        "caixas_deteccao_inicial": caixas_iniciais,
        "caixas_recorte_preliminar": caixas_pre,
        "janela_final_box": janela_final_box,
        "caixas_recorte": caixas_recorte,
        "detecoes_brutas": caixas_recorte,
        "digitos_brutos": digitos_brutos,
        "detecoes_selecionadas": digitos_selecionados,
        "detecoes_descartadas": pos["descartadas"] if leitura_valida_localizada else [],
        "nao_digitos_brutos": pos.get("nao_digitos_brutos", []),
        "pos_filtro": {k: pos[k] for k in ("mediana_altura", "mediana_largura",
                                           "mediana_centro_y") if k in pos},
        "geometria": geometria,
        "digitos_detectados": digitos_ordenados,
        "leitura_detectada_bruta": leitura_bruta,
        "leitura": leitura_bruta,
        "recorte_preliminar": recorte_preliminar,
        "recorte_corrigido": recorte_corrigido,
        "recorte": recorte_corrigido,
        "resultado_final": res_inicial,
        "resultado_recorte": resultado_recorte,
    }
# --------------------------------------------------------------------------
# Saídas: avisos de confiabilidade, JSON e imagens anotadas
# --------------------------------------------------------------------------

def gerar_avisos(barcode: dict[str, Any], resultado: dict[str, Any]) -> list[str]:
    """Registra limitações explícitas (nada é corrigido sem nova evidência)."""
    avisos: list[str] = []
    if not barcode["detectado"]:
        avisos.append("Código de barras do selo não detectado pelas variantes "
                      "testadas (original/cinza/CLAHE); ID do hidrômetro incerto.")
    janela_localizada = bool(resultado.get("janela_localizada"))
    if not janela_localizada:
        avisos.append("Janela dos roletes não localizada (sem 'window' nem "
                      "'meter' utilizável); nenhuma leitura é considerada válida.")
        return avisos
    if resultado.get("fallback_usado"):
        avisos.append("Fallback para classe 'meter' foi necessário; a janela "
                      "foi buscada dentro do recorte do medidor.")
    geo = resultado.get("geometria") or {}
    if geo.get("angulo_graus") is not None and abs(geo["angulo_graus"]) >= ANGULO_MINIMO_CORRECAO:
        avisos.append(f"Inclinação estimada de {geo['angulo_graus']:.2f}°; rotação "
                      "rígida aplicada ao recorte preliminar.")
    if geo.get("perspectiva_motivo"):
        avisos.append(f"Perspectiva não aplicada: {geo['perspectiva_motivo']}.")
    if resultado.get("detecoes_descartadas"):
        n_desc = len(resultado["detecoes_descartadas"])
        avisos.append(f"{n_desc} detecção(ões) descartada(s) por critérios "
                      "geométricos; veja 'detecoes_descartadas' no JSON.")
    n = len(resultado["digitos_detectados"])
    if n == 0:
        avisos.append("Nenhum dígito selecionado após o pós-filtro; "
                      "leitura_detectada_bruta vazia não é confiável.")
    else:
        txt = ", ".join(f"'{d['classe']}' ({d['confianca']:.2f})"
                        for d in resultado["digitos_detectados"])
        avisos.append(f"Leitura bruta baseada em {n} dígito(s) selecionado(s): {txt}. "
                      "A Fase 1A não valida a quantidade esperada de roletes nem "
                      "interpreta transições; confirme visualmente.")
    return avisos


def _anotar_caixas(img: np.ndarray, caixas: list[dict[str, Any]],
                   cor: tuple[int, int, int], mostrar_rotulo: bool = True) -> np.ndarray:
    """Desenha caixas (BGR) com rótulo classe+confiança; retorna cópia."""
    out = img.copy()
    espessura = max(1, int(round(min(out.shape[:2]) / 400)))
    for c in caixas:
        x1, y1, x2, y2 = (int(round(v)) for v in c["bbox_xyxy"])
        cv2.rectangle(out, (x1, y1), (x2, y2), cor, espessura)
        if mostrar_rotulo:
            rotulo = f"{c['classe']} {c['confianca']:.2f}"
            (tw, th), _ = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 4, y1)
            cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 4, ty), cor, -1)
            cv2.putText(out, rotulo, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def salvar_resultados(base: str, saida_dir: Path, dados: dict[str, Any],
                      img_normalizada: np.ndarray,
                      resultado: dict[str, Any]) -> dict[str, str]:
    """Salva o JSON e as 5 imagens de inspeção da Fase 1A.

    01 foto normalizada (EXIF) · 02 janela na foto · 03 recorte preliminar ·
    04 recorte corrigido · 05 recorte final com selecionadas (verde) e
    descartadas (vermelho) diferenciadas.
    """
    caminhos: dict[str, str] = {}
    caminho_json = saida_dir / f"{base}_resultado.json"
    caminho_json.write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    caminhos["json"] = str(caminho_json)

    def _salvar(sufixo: str, imagem: np.ndarray | None) -> None:
        if imagem is None or getattr(imagem, "size", 0) == 0:
            return
        destino = saida_dir / f"{base}_{sufixo}.jpg"
        if salvar_imagem_unicode(destino, imagem):
            caminhos[sufixo] = str(destino)

    # 01 — fotografia original normalizada (EXIF), sem anotações.
    _salvar("01_foto_normalizada", img_normalizada)

    # 02 — janela detectada na fotografia (todas as caixas iniciais).
    _salvar("02_janela_detectada", _anotar_caixas(
        img_normalizada,
        resultado.get("caixas_deteccao_inicial", []),
        cor=(255, 180, 0)))

    # 03 — recorte preliminar (antes da correção geométrica).
    rec_pre = resultado.get("recorte_preliminar")
    _salvar("03_recorte_preliminar", _anotar_caixas(
        rec_pre,
        resultado.get("caixas_recorte_preliminar", []),
        cor=(255, 180, 0)) if rec_pre is not None else None)

    # 04 — recorte após correção geométrica (rotação rígida; sem deformação).
    _salvar("04_recorte_corrigido", resultado.get("recorte_corrigido"))

    # 05 — recorte final: selecionadas em verde, descartadas em vermelho.
    rec_fin = resultado.get("recorte_corrigido")
    if rec_fin is not None:
        anotada = _anotar_caixas(rec_fin,
                                 resultado.get("detecoes_descartadas", []),
                                 cor=(0, 0, 255))
        anotada = _anotar_caixas(anotada,
                                 resultado.get("detecoes_selecionadas", []),
                                 cor=(0, 200, 0))
        _salvar("05_recorte_final_anotado", anotada)

    # Compatibilidade Fase 0 (nomes antigos) quando disponíveis.
    detec = saida_dir / f"{base}_deteccao.jpg"
    if resultado.get("resultado_final") is not None:
        try:
            if resultado["resultado_final"].save(str(detec)):
                caminhos["deteccao_anotada"] = str(detec)
        except Exception:
            pass
    if rec_fin is not None:
        leg = saida_dir / f"{base}_recorte_window.jpg"
        if salvar_imagem_unicode(leg, rec_fin):
            caminhos["recorte_window"] = str(leg)
    return caminhos
def analisar_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lê hidrômetros analógicos a partir de fotografia (Fase 1A).")
    parser.add_argument("--imagem", required=True,
                        help="Caminho da fotografia do hidrômetro.")
    parser.add_argument("--modelo", default="best.pt",
                        help="Caminho do modelo YOLO (padrão: best.pt).")
    parser.add_argument("--saida", default="saida",
                        help="Diretório de saída para JSON e imagens anotadas "
                             "(padrão: saida).")
    parser.add_argument("--conf-inicial", type=float, default=CONF_DETECCAO_INICIAL,
                        help="Confiança mínima da detecção inicial (padrão: 0.25).")
    parser.add_argument("--conf-recorte", type=float, default=CONF_DETECCAO_RECORTE,
                        help="Confiança mínima no recorte (padrão: 0.20).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = analisar_argumentos(argv)
    imagem_path = Path(args.imagem)
    modelo_path = Path(args.modelo)
    saida_dir = Path(args.saida)

    try:
        validar_arquivo_existe(imagem_path, "Imagem")
        validar_arquivo_existe(modelo_path, "Modelo")
        img, orientacao_exif = ler_imagem_bgr(imagem_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2

    saida_dir.mkdir(parents=True, exist_ok=True)

    try:
        modelo = YOLO(str(modelo_path))
    except Exception as exc:
        print(f"Erro ao carregar o modelo '{modelo_path}': {exc}", file=sys.stderr)
        return 2

    hash_modelo = sha256_arquivo(modelo_path)
    barcode = ler_codigo_barras(img)
    resultado = processar_imagem(modelo, img, args.conf_inicial, args.conf_recorte)
    avisos = gerar_avisos(barcode, resultado)

    dados: dict[str, Any] = {
        "imagem": str(imagem_path),
        "modelo": str(modelo_path),
        "modelo_sha256": hash_modelo,
        "modelo_sha256_confere": hash_modelo == SHA256_MODELO_ESPERADO,
        "classes_modelo": {str(k): v for k, v in modelo.names.items()},
        "exif_orientacao": orientacao_exif,
        "imagem_shape_apos_exif": list(img.shape),
        "limiares": {"conf_inicial": args.conf_inicial,
                     "conf_recorte": args.conf_recorte},
        "id_hidrometro": barcode["id_hidrometro"],
        "codigo_barras": barcode,
        # --- Fase 1A -------------------------------------------------------
        "fase": "1A",
        "selecao_janela": resultado["selecao_janela"],
        "fallback_usado": resultado["fallback_usado"],
        "janela_localizada": resultado["janela_localizada"],
        "janela_detectada": resultado["window_box"] is not None,
        "window_box": resultado["window_box"],
        "meter_box": resultado["meter_box"],
        "janela_final_box": resultado.get("janela_final_box"),
        "geometria": resultado["geometria"],
        "pos_filtro": resultado.get("pos_filtro", {}),
        # leitura bruta dos selecionados — NÃO validada, NÃO completa por padrão
        "leitura_detectada_bruta": resultado["leitura_detectada_bruta"],
        "leitura": resultado["leitura_detectada_bruta"],
        "digitos_detectados": resultado["digitos_detectados"],
        "detecoes_brutas": resultado["detecoes_brutas"],
        "detecoes_selecionadas": resultado["detecoes_selecionadas"],
        "detecoes_descartadas": resultado["detecoes_descartadas"],
        "caixas_deteccao_inicial": resultado["caixas_deteccao_inicial"],
        "caixas_recorte_preliminar": resultado.get("caixas_recorte_preliminar", []),
        "caixas_recorte": resultado["caixas_recorte"],
        "caixas_finais": resultado["caixas_recorte"],
        "avisos": avisos,
        "processado_em_utc": datetime.now(timezone.utc).isoformat(),
    }

    base = imagem_path.stem
    dados["arquivos_saida"] = {
        "json": str(saida_dir / f"{base}_resultado.json"),
        "01_foto_normalizada": str(saida_dir / f"{base}_01_foto_normalizada.jpg"),
        "02_janela_detectada": str(saida_dir / f"{base}_02_janela_detectada.jpg"),
        "03_recorte_preliminar": str(saida_dir / f"{base}_03_recorte_preliminar.jpg"),
        "04_recorte_corrigido": str(saida_dir / f"{base}_04_recorte_corrigido.jpg"),
        "05_recorte_final_anotado": str(saida_dir / f"{base}_05_recorte_final_anotado.jpg"),
        "deteccao_anotada": str(saida_dir / f"{base}_deteccao.jpg"),
        "recorte_window": str(saida_dir / f"{base}_recorte_window.jpg"),
    }
    caminhos = salvar_resultados(base, saida_dir, dados, img, resultado)

    print(f"ID do Hidrômetro: {barcode['id_hidrometro']}")
    print(f"Leitura detectada bruta: {resultado['leitura_detectada_bruta']}")
    for d in resultado["digitos_detectados"]:
        print(f" - Dígito '{d['classe']}' (confiança: {d['confianca']:.2f})")
    for aviso in avisos:
        print(f"Aviso: {aviso}", file=sys.stderr)
    print(f"JSON de saída: {caminhos.get('json', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())