# Controller/multistream_controller.py

from pathlib import Path

import torch


class MultiStreamController:
    """
    多流研究流程控制器。

    Controller 職責：
        1. 取得 View 中使用者選擇的圖片路徑。
        2. 取得使用者勾選的特徵流。
        3. 呼叫 MultiStreamModelManager。
        4. 保存 Model 回傳的 Feature Tensor。
        5. 將結果交給 FeatureMapView 顯示。
        6. 更新按鈕與狀態文字。

    不負責：
        1. 圖片標準化。
        2. CNN 模型建立。
        3. CNN 前向傳播細節。
        4. Feature shape 驗證。
        5. Wavelet Fusion 演算法。
    """

    def __init__(
        self,
        view,
        model_manager,
    ):
        self.view = view
        self.model_manager = model_manager

        # 保存目前研究影像的路徑
        self.rgb_image_path = ""
        self.gradient_image_path = ""

        # 保存 Model 回傳的特徵
        self.features = {
            "rgb_vgg16": None,
            "rgb_googlenet": None,
            "gradient_vgg16": None,
            "fused_feature": None,
        }

        self.is_running = False

        self.bind_events()
        self.update_button_states()

    # ==================================================
    # 1. 綁定 View 事件
    # ==================================================
    def bind_events(self):
        panel = self.view.multistream_panel

        panel.extract_feature_btn.clicked.connect(
            self.handle_extract_features
        )

        panel.visualize_feature_btn.clicked.connect(
            self.handle_visualize_features
        )

        panel.fusion_btn.clicked.connect(
            self.handle_fusion
        )

        panel.stream1_check.toggled.connect(
            self.update_button_states
        )

        panel.stream2_check.toggled.connect(
            self.update_button_states
        )

        panel.stream3_check.toggled.connect(
            self.update_button_states
        )

        panel.fusion_method_combo.currentTextChanged.connect(
            self.handle_fusion_method_changed
        )

    # ==================================================
    # 2. 取得 View 中的影像路徑
    # ==================================================
    def get_input_paths(self):
        """
        預期 MultiStreamResearchView 提供：

            get_rgb_image_path()
            get_gradient_image_path()

        第一、第二流使用 RGB 圖片；
        第三流使用已經產生好的 Gradient 圖片。
        """

        rgb_path = (
            self.view.get_rgb_image_path()
        )

        gradient_path = (
            self.view.get_gradient_image_path()
        )

        return (
            rgb_path.strip(),
            gradient_path.strip(),
        )

    # ==================================================
    # 3. 驗證輸入路徑
    # ==================================================
    @staticmethod
    def validate_image_path(
        image_path,
        image_name,
    ):
        if not image_path:
            raise ValueError(
                f"尚未選擇{image_name}"
            )

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"找不到{image_name}：{path}"
            )

        if not path.is_file():
            raise ValueError(
                f"{image_name}不是檔案：{path}"
            )

    # ==================================================
    # 4. 執行所選特徵流
    # ==================================================
    def handle_extract_features(self):
        if self.is_running:
            return

        selected_streams = (
            self.view.multistream_panel
            .get_selected_streams()
        )

        if not any(selected_streams.values()):
            self.update_status(
                "至少須選擇一個特徵流"
            )
            return

        try:
            self.set_running_state(True)

            rgb_path, gradient_path = (
                self.get_input_paths()
            )

            # 第一流或第二流需要 RGB 圖片
            rgb_required = (
                selected_streams["rgb_vgg16"]
                or selected_streams[
                    "rgb_googlenet"
                ]
            )

            # 第三流需要 Gradient 圖片
            gradient_required = (
                selected_streams[
                    "gradient_vgg16"
                ]
            )

            if rgb_required:
                self.validate_image_path(
                    rgb_path,
                    "RGB 圖片",
                )

            if gradient_required:
                self.validate_image_path(
                    gradient_path,
                    "Gradient 圖片",
                )

            self.rgb_image_path = rgb_path
            self.gradient_image_path = (
                gradient_path
            )

            # 清除上一張圖片的 Feature
            self.clear_features(
                clear_view=True
            )

            rgb_tensor = None
            gradient_tensor = None

            # Manager 已負責圖片讀取、RGB 轉換與標準化
            if rgb_required:
                self.update_status(
                    "正在載入 RGB 圖片"
                )

                rgb_tensor = (
                    self.model_manager
                    .load_image_as_tensor(
                        rgb_path
                    )
                )

            if gradient_required:
                self.update_status(
                    "正在載入 Gradient 圖片"
                )

                gradient_tensor = (
                    self.model_manager
                    .load_image_as_tensor(
                        gradient_path
                    )
                )

            # ------------------------------------------
            # 第一流：RGB + VGG16
            # ------------------------------------------
            if selected_streams[
                "rgb_vgg16"
            ]:
                self.update_status(
                    "正在擷取第一流 "
                    "RGB + VGG16 特徵"
                )

                self.features[
                    "rgb_vgg16"
                ] = (
                    self.model_manager
                    .extract_first_stream_feature(
                        rgb_tensor
                    )
                )

            # ------------------------------------------
            # 第二流：RGB + GoogLeNet
            # ------------------------------------------
            if selected_streams[
                "rgb_googlenet"
            ]:
                self.update_status(
                    "正在擷取第二流 "
                    "RGB + GoogLeNet 特徵"
                )

                self.features[
                    "rgb_googlenet"
                ] = (
                    self.model_manager
                    .extract_second_stream_feature(
                        rgb_tensor
                    )
                )

            # ------------------------------------------
            # 第三流：Gradient + VGG16
            # ------------------------------------------
            if selected_streams[
                "gradient_vgg16"
            ]:
                self.update_status(
                    "正在擷取第三流 "
                    "Gradient + VGG16 特徵"
                )

                self.features[
                    "gradient_vgg16"
                ] = (
                    self.model_manager
                    .extract_third_stream_feature(
                        gradient_tensor
                    )
                )

            self.update_status(
                self.build_extraction_summary()
            )

            # 特徵擷取完成後直接交給獨立 FeatureMapView
            self.refresh_feature_map_view()

        except Exception as error:
            self.update_status(
                f"特徵擷取失敗：{error}"
            )

        finally:
            self.set_running_state(False)
            self.update_button_states()

    # ==================================================
    # 5. 一次執行完整三流與融合
    # ==================================================
    def handle_fusion(self):
        """
        直接呼叫 Model Manager 的 extract_fused_feature()。

        Controller 不自行執行：
            - 三流 shape 驗證
            - FeatureFusionModel.forward()
            - Wavelet Fusion
        """

        if self.is_running:
            return

        fusion_method_text = (
            self.view.multistream_panel
            .get_fusion_method()
        )

        if fusion_method_text == "None":
            self.update_status(
                "請先選擇融合方法"
            )
            return

        try:
            self.set_running_state(True)

            rgb_path, gradient_path = (
                self.get_input_paths()
            )

            self.validate_image_path(
                rgb_path,
                "RGB 圖片",
            )

            self.validate_image_path(
                gradient_path,
                "Gradient 圖片",
            )

            self.update_status(
                "正在載入三流輸入圖片"
            )

            rgb_tensor = (
                self.model_manager
                .load_image_as_tensor(
                    rgb_path
                )
            )

            gradient_tensor = (
                self.model_manager
                .load_image_as_tensor(
                    gradient_path
                )
            )

            # 將 View 選擇的方法設定至 Manager
            self.set_model_fusion_method(
                fusion_method_text
            )

            self.update_status(
                f"正在執行三流 "
                f"{fusion_method_text}"
            )

            # Manager 一次完成：
            # 三流擷取 → shape 驗證 → Feature Fusion
            outputs = (
                self.model_manager
                .extract_fused_feature(
                    rgb_tensor=rgb_tensor,
                    gradient_tensor=(
                        gradient_tensor
                    ),
                )
            )

            # 接收 Model 回傳結果
            self.features.update(
                outputs
            )

            self.refresh_feature_map_view(
                selected_key="fused_feature"
            )

            fused_shape = tuple(
                self.features[
                    "fused_feature"
                ].shape
            )

            self.update_status(
                "三流特徵融合完成，"
                f"輸出 shape：{fused_shape}"
            )

        except Exception as error:
            self.update_status(
                f"特徵融合失敗：{error}"
            )

        finally:
            self.set_running_state(False)
            self.update_button_states()

    # ==================================================
    # 6. 設定 Model 的融合方法
    # ==================================================
    def set_model_fusion_method(
        self,
        fusion_method_text,
    ):
        """
        不重新建立 FeatureFusionModel。

        只修改 Manager 既有
        feature_fusion_model 的 method。
        """

        method_map = {
            "Sum Fusion": "sum",
            "Mean Fusion": "mean",
            "Max Fusion": "maximum",
            "Wavelet Fusion": "wavelet",
        }

        method_value = method_map.get(
            fusion_method_text
        )

        if method_value is None:
            raise ValueError(
                f"不支援的融合方法："
                f"{fusion_method_text}"
            )

        # feature_fusion_model.method 原本是 FusionMethod
        method_type = type(
            self.model_manager
            .feature_fusion_model
            .method
        )

        self.model_manager.feature_fusion_model.method = (
            method_type(
                method_value
            )
        )

    # ==================================================
    # 7. 更新特徵圖顯示
    # ==================================================
    def handle_visualize_features(self):
        if not self.has_any_feature():
            self.update_status(
                "目前沒有可視覺化的特徵"
            )
            return

        self.refresh_feature_map_view()

        self.update_status(
            "特徵圖顯示已更新"
        )

    def refresh_feature_map_view(
        self,
        selected_key=None,
    ):
        ready_features = {
            key: feature
            for key, feature
            in self.features.items()
            if feature is not None
        }

        self.view.feature_map_view.set_features(
            ready_features
        )

        if selected_key is not None:
            self.view.feature_map_view.select_feature(
                selected_key
            )

    # ==================================================
    # 8. 組合特徵擷取摘要
    # ==================================================
    def build_extraction_summary(self):
        completed = []

        if self.features[
            "rgb_vgg16"
        ] is not None:
            completed.append(
                "第一流"
            )

        if self.features[
            "rgb_googlenet"
        ] is not None:
            completed.append(
                "第二流"
            )

        if self.features[
            "gradient_vgg16"
        ] is not None:
            completed.append(
                "第三流"
            )

        if not completed:
            return "未產生任何特徵"

        return (
            "特徵擷取完成："
            + "、".join(completed)
        )

    # ==================================================
    # 9. UI 狀態控制
    # ==================================================
    def handle_fusion_method_changed(
        self,
        _text,
    ):
        self.update_button_states()

    def set_running_state(
        self,
        is_running,
    ):
        self.is_running = is_running

        self.view.multistream_panel.set_running_state(
            is_running
        )

    def update_button_states(self):
        panel = self.view.multistream_panel

        panel.visualize_feature_btn.setEnabled(
            self.has_any_feature()
            and not self.is_running
        )

        fusion_method_selected = (
            panel.get_fusion_method()
            != "None"
        )

        panel.fusion_btn.setEnabled(
            fusion_method_selected
            and not self.is_running
        )

    def update_status(
        self,
        message,
    ):
        self.view.update_stream_status(
            message
        )

    # ==================================================
    # 10. Feature 狀態
    # ==================================================
    def has_any_feature(self):
        return any(
            feature is not None
            for feature in self.features.values()
        )

    def clear_features(
        self,
        clear_view=False,
    ):
        for key in self.features:
            self.features[key] = None

        if clear_view:
            self.view.feature_map_view.clear()

    # ==================================================
    # 11. 程式結束
    # ==================================================
    def shutdown(self):
        self.clear_features(
            clear_view=True
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()