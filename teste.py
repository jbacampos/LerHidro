import cv2
from ultralytics import YOLO
from pyzbar.pyzbar import decode

# 1. Carrega a imagem e o modelo
imagem_path = "Hidrômetro_alta_res.jpg"  # ajuste se o nome do arquivo for diferente
img = cv2.imread(imagem_path)
modelo = YOLO("best.pt")

# 2. Tenta ler o código de barras (original, cinza e com alto contraste)
id_hidrometro = "Não detectado"
cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(cinza)

for tentativa in [img, cinza, clahe]:
    codigos = decode(tentativa)
    if codigos:
        id_hidrometro = codigos[0].data.decode("utf-8")
        break

print(f"ID do Hidrômetro: {id_hidrometro}")

# 3. Passo 1: Encontra a janela dos roletes ('window')
res_inicial = modelo(img, conf=0.25)
window_box = None

for box in res_inicial[0].boxes:
    nome_classe = modelo.names[int(box.cls[0])]
    if nome_classe == "window":
        window_box = box.xyxy[0].tolist()
        break

# 4. Passo 2: Se achou a janela, recorta em alta resolução e lê os dígitos
if window_box:
    h, w, _ = img.shape
    x1, y1, x2, y2 = map(int, window_box)
    # Adiciona uma pequena margem (10%) ao redor da janela
    pad_x = int((x2 - x1) * 0.1)
    pad_y = int((y2 - y1) * 0.1)
    recorte = img[max(0, y1 - pad_y):min(h, y2 + pad_y), max(0, x1 - pad_x):min(w, x2 + pad_x)]
    
    # Salva o recorte para você ver o que a IA está enxergando
    cv2.imwrite("recorte_window.jpg", recorte)
    
    # Roda o YOLO novamente apenas no recorte
    resultados = modelo(recorte, conf=0.20)
else:
    resultados = res_inicial

# 5. Filtra APENAS dígitos (ignora 'meter' e 'window') e ordena da esquerda para a direita
digitos = []
for box in resultados[0].boxes:
    nome_classe = modelo.names[int(box.cls[0])]
    if nome_classe.isdigit():
        confianca = float(box.conf[0])
        dx1 = float(box.xyxy[0][0])
        digitos.append((dx1, nome_classe, confianca))

digitos.sort(key=lambda item: item[0])
leitura = "".join([d[1] for d in digitos])

print(f"Leitura dos dígitos: {leitura}")
for _, d, c in digitos:
    print(f" - Dígito '{d}' (confiança: {c:.2f})")

resultados[0].save("resultado_teste.jpg")