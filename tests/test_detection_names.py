import numpy as np

from vision.detection.yolo_tracker import nested_keep, openvino_dir


def test_openvino_dir_is_recognised_by_ultralytics():
    # Ultralytics identifie un modèle OpenVINO par le suffixe « _openvino_model » du dossier
    assert openvino_dir("yolo26n.pt", 640).name == "yolo26n_640_openvino_model"
    assert openvino_dir("models/yolo26s.pt", 960, int8=True).name == "yolo26s_960_int8_openvino_model"


def test_nested_boxes_removed_but_neighbours_kept():
    xyxy = np.array([[100, 100, 300, 400],      # camion entier
                     [120, 110, 290, 220],      # cabine du même camion (contenue à 100 %)
                     [310, 150, 400, 260],      # voiture voisine (pas de recouvrement)
                     [250, 350, 360, 460],      # voiture qui chevauche un peu le camion (< 80 %)
                     [130, 120, 140, 160]])     # feu tricolore dans le cadre : jamais supprimé
    cls = np.array([7, 7, 2, 2, 9])
    assert nested_keep(xyxy, cls, 0.8).tolist() == [0, 2, 3, 4]
    assert len(nested_keep(xyxy, cls, 0.0)) == 5     # filtre désactivé
