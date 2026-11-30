from vision.detection.yolo_tracker import openvino_dir


def test_openvino_dir_is_recognised_by_ultralytics():
    # Ultralytics identifie un modèle OpenVINO par le suffixe « _openvino_model » du dossier
    assert openvino_dir("yolo26n.pt", 640).name == "yolo26n_640_openvino_model"
    assert openvino_dir("models/yolo26s.pt", 960, int8=True).name == "yolo26s_960_int8_openvino_model"
