"""Paridad con `preprocessing()` del notebook de entrenamiento (Red_siamesa-v1)."""
import cv2
import numpy as np
from app.config.ajustes import Ajustes
from app.ml.preprocesamiento import preparar_imagen

IMG_SIZE, CENTER_CROP, MEDIA, DESV = 160, 200, 0.5, 0.5

def preprocessing_notebook(path):  # (sin augmentation ni torch)
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    height, weight = img.shape[:2]
    t, l = (height - CENTER_CROP) // 2, (weight - CENTER_CROP) // 2
    img = img[t:t + CENTER_CROP, l:l + CENTER_CROP]
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = img.astype(np.float32) / 255.0
    x = (x - MEDIA) / DESV
    return np.ascontiguousarray(x.transpose(2, 0, 1))

def test_misma_salida_que_el_entrenamiento_con_imagen_lfw_250(tmp_path):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (250, 250, 3), dtype=np.uint8)
    ruta = tmp_path / "lfw.png"
    cv2.imwrite(str(ruta), img)
    ajustes = Ajustes()  # valores por defecto
    ours = preparar_imagen(ruta.read_bytes(), ajustes)
    assert ours.shape == (3, 160, 160) and ours.dtype == np.float32
    assert np.array_equal(ours, preprocessing_notebook(ruta))

def test_con_fotograma_de_camara_recorta_el_80_por_ciento_central():
    from app.ml.preprocesamiento import recortar_region_fija
    cuadro = np.zeros((480, 640, 3), np.uint8)
    rec = recortar_region_fija(cuadro, Ajustes())
    assert rec.shape[:2] == (384, 384)  # 0.8 * min(480, 640)
