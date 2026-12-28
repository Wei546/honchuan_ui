# 從 pathlib 模組匯入 Path 類別用於處理與驗證檔案路徑。
from pathlib import Path

# 匯入 PyTorch 核心函式庫用於清理顯示卡記憶體快取。
import torch


# 定義協調三路特徵擷取、特徵融合與特徵圖顯示的控制器類別。
class MultiStreamController:
    # 類別文件字串說明多流研究流程控制器的職責範圍與不負責項目。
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

    # 定義初始化方法並保存研究頁面視圖、模型管理器與初始狀態。
    def __init__(
        self,
        # 接收多流研究操作介面視圖物件。
        view,
        # 接收負責模型載入與運算的多流模型管理器物件。
        model_manager,
    ):
        # 儲存多流研究頁面視圖實例。
        self.view = view
        # 儲存多流模型管理器實例。
        self.model_manager = model_manager

        # 初始化彩色影像檔案路徑字串為空字串。
        self.rgb_image_path = ""
        # 初始化梯度影像檔案路徑字串為空字串。
        self.gradient_image_path = ""

        # 初始化儲存各路特徵與融合特徵張量的字典。
        self.features = {
            # 存放第一流彩色 VGG16 特徵張量預設為 None。
            "rgb_vgg16": None,
            # 存放第二流彩色 GoogLeNet 特徵張量預設為 None。
            "rgb_googlenet": None,
            # 存放第三流梯度 VGG16 特徵張量預設為 None。
            "gradient_vgg16": None,
            # 存放三流融合後特徵張量預設為 None。
            "fused_feature": None,
        }

        # 初始化任務執行狀態旗標為 False。
        self.is_running = False

        # 呼叫方法綁定研究面板的操作控制項事件。
        self.bind_events()
        # 根據初始狀態更新面板按鈕的啟用與停用權限。
        self.update_button_states()

    # 定義將研究面板按鈕與下拉選單信號連接至控制器處理方法的方法。
    def bind_events(self):
        # 取得視圖中的多流控制面板元件。
        panel = self.view.multistream_panel

        # 將擷取特徵按鈕點擊信號連接至特徵擷取處理方法。
        panel.extract_feature_btn.clicked.connect(
            # 指定點擊擷取按鈕時呼叫的處理方法。
            self.handle_extract_features
        )

        # 將視覺化特徵按鈕點擊信號連接至特徵圖顯示處理方法。
        panel.visualize_feature_btn.clicked.connect(
            # 指定點擊視覺化按鈕時呼叫的處理方法。
            self.handle_visualize_features
        )

        # 將執行融合按鈕點擊信號連接至三流特徵融合處理方法。
        panel.fusion_btn.clicked.connect(
            # 指定點擊融合按鈕時呼叫的處理方法。
            self.handle_fusion
        )

        # 將第一流核取方塊狀態切換信號連接至按鈕狀態更新方法。
        panel.stream1_check.toggled.connect(
            # 指定核取狀態變更時呼叫的更新方法。
            self.update_button_states
        )

        # 將第二流核取方塊狀態切換信號連接至按鈕狀態更新方法。
        panel.stream2_check.toggled.connect(
            # 指定核取狀態變更時呼叫的更新方法。
            self.update_button_states
        )

        # 將第三流核取方塊狀態切換信號連接至按鈕狀態更新方法。
        panel.stream3_check.toggled.connect(
            # 指定核取狀態變更時呼叫的更新方法。
            self.update_button_states
        )

        # 將融合方法下拉選單文字變更信號連接至對應處理方法。
        panel.fusion_method_combo.currentTextChanged.connect(
            # 指定選單選項變更時呼叫的處理方法。
            self.handle_fusion_method_changed
        )

    # 定義從視圖取得彩色影像與梯度影像輸入路徑並去除前後空白的方法。
    def get_input_paths(self):
        # 方法文件字串說明視圖需提供的路徑取得方法與各流對應的圖片類型。
        """
        預期 MultiStreamResearchView 提供：

            get_rgb_image_path()
            get_gradient_image_path()

        第一、第二流使用 RGB 圖片；
        第三流使用已經產生好的 Gradient 圖片。
        """

        # 從視圖取得使用者選擇的原始彩色影像路徑。
        rgb_path = (
            self.view.get_rgb_image_path()
        )

        # 從視圖取得使用者選擇的梯度影像路徑。
        gradient_path = (
            self.view.get_gradient_image_path()
        )

        # 去除兩條路徑字串前後多餘空白後以元組形式回傳。
        return (
            # 清理彩色影像路徑前後空白字元。
            rgb_path.strip(),
            # 清理梯度影像路徑前後空白字元。
            gradient_path.strip(),
        )

    # 定義驗證指定影像路徑非空且確實指向實體檔案的靜態方法。
    @staticmethod
    def validate_image_path(
        # 接收待檢查的影像檔案路徑字串。
        image_path,
        # 接收用於錯誤提示的影像類型顯示名稱。
        image_name,
    ):
        # 若路徑字串為空則拋出尚未選擇影像的數值錯誤。
        if not image_path:
            # 拋出包含影像類型名稱的錯誤訊息。
            raise ValueError(
                f"尚未選擇{image_name}"
            )

        # 將路徑字串轉換為 Path 物件以便進行檔案系統檢查。
        path = Path(image_path)

        # 若路徑在檔案系統中不存在則拋出找不到檔案錯誤。
        if not path.exists():
            # 拋出包含具體遺失路徑的錯誤訊息。
            raise FileNotFoundError(
                f"找不到{image_name}：{path}"
            )

        # 若路徑指向目錄而非一般實體檔案則拋出數值錯誤。
        if not path.is_file():
            # 拋出路徑非檔案的錯誤訊息。
            raise ValueError(
                f"{image_name}不是檔案：{path}"
            )

    # 定義依照使用者勾選的特徵流依序載入影像並擷取特徵的方法。
    def handle_extract_features(self):
        # 若目前已有運算任務正在執行則直接返回避免重複觸發。
        if self.is_running:
            return

        # 從多流控制面板取得各特徵流的勾選狀態字典。
        selected_streams = (
            # 存取控制面板並讀取勾選狀態。
            self.view.multistream_panel
            .get_selected_streams()
        )

        # 若使用者未勾選任何一個特徵流則更新狀態列提示並中止執行。
        if not any(selected_streams.values()):
            # 顯示至少須選擇一個特徵流的提示文字。
            self.update_status(
                "至少須選擇一個特徵流"
            )
            return

        # 嘗試驗證路徑、載入圖片並執行勾選的特徵流模型推論。
        try:
            # 切換控制器與面板為執行中狀態以鎖定介面操作。
            self.set_running_state(True)

            # 從視圖取得清理後的彩色與梯度影像路徑。
            rgb_path, gradient_path = (
                self.get_input_paths()
            )

            # 判斷第一流或第二流是否被勾選以決定是否需要彩色圖片。
            rgb_required = (
                # 檢查是否勾選第一流彩色 VGG16 模型。
                selected_streams["rgb_vgg16"]
                # 或檢查是否勾選第二流彩色 GoogLeNet 模型。
                or selected_streams[
                    "rgb_googlenet"
                ]
            )

            # 判斷第三流是否被勾選以決定是否需要梯度圖片。
            gradient_required = (
                # 檢查是否勾選第三流梯度 VGG16 模型。
                selected_streams[
                    "gradient_vgg16"
                ]
            )

            # 若需要彩色圖片則驗證彩色影像路徑是否有效。
            if rgb_required:
                # 檢查彩色影像檔案路徑存在性。
                self.validate_image_path(
                    # 傳入彩色影像路徑字串。
                    rgb_path,
                    # 傳入彩色影像顯示名稱。
                    "RGB 圖片",
                )

            # 若需要梯度圖片則驗證梯度影像路徑是否有效。
            if gradient_required:
                # 檢查梯度影像檔案路徑存在性。
                self.validate_image_path(
                    # 傳入梯度影像路徑字串。
                    gradient_path,
                    # 傳入梯度影像顯示名稱。
                    "Gradient 圖片",
                )

            # 保存本次驗證通過的彩色影像路徑。
            self.rgb_image_path = rgb_path
            # 保存本次驗證通過的梯度影像路徑。
            self.gradient_image_path = (
                gradient_path
            )

            # 清除先前快取的特徵張量並同步清空特徵圖顯示視圖。
            self.clear_features(
                # 指定同時清空特徵圖顯示元件內容。
                clear_view=True
            )

            # 初始化彩色影像輸入張量變數為 None。
            rgb_tensor = None
            # 初始化梯度影像輸入張量變數為 None。
            gradient_tensor = None

            # 若需要彩色圖片則更新狀態並呼叫管理器載入為標準化張量。
            if rgb_required:
                # 更新狀態列提示正在載入彩色圖片。
                self.update_status(
                    "正在載入 RGB 圖片"
                )

                # 透過模型管理器讀取彩色圖片並轉換為批次張量。
                rgb_tensor = (
                    # 存取模型管理器並呼叫影像張量載入方法。
                    self.model_manager
                    .load_image_as_tensor(
                        # 傳入彩色影像檔案路徑。
                        rgb_path
                    )
                )

            # 若需要梯度圖片則更新狀態並呼叫管理器載入為標準化張量。
            if gradient_required:
                # 更新狀態列提示正在載入梯度圖片。
                self.update_status(
                    "正在載入 Gradient 圖片"
                )

                # 透過模型管理器讀取梯度圖片並轉換為批次張量。
                gradient_tensor = (
                    # 存取模型管理器並呼叫影像張量載入方法。
                    self.model_manager
                    .load_image_as_tensor(
                        # 傳入梯度影像檔案路徑。
                        gradient_path
                    )
                )

            # 若勾選第一流則更新狀態並使用 VGG16 擷取彩色影像特徵。
            if selected_streams[
                "rgb_vgg16"
            ]:
                # 更新狀態列提示正在擷取第一流特徵。
                self.update_status(
                    # 顯示正在擷取第一流的進度前綴。
                    "正在擷取第一流 "
                    # 附上第一流模型架構名稱。
                    "RGB + VGG16 特徵"
                )

                # 呼叫模型管理器擷取第一流特徵並儲存至特徵字典。
                self.features[
                    "rgb_vgg16"
                ] = (
                    # 存取模型管理器並執行第一流前向推論。
                    self.model_manager
                    .extract_first_stream_feature(
                        # 傳入前處理後的彩色影像張量。
                        rgb_tensor
                    )
                )

            # 若勾選第二流則更新狀態並使用 GoogLeNet 擷取彩色影像特徵。
            if selected_streams[
                "rgb_googlenet"
            ]:
                # 更新狀態列提示正在擷取第二流特徵。
                self.update_status(
                    # 顯示正在擷取第二流的進度前綴。
                    "正在擷取第二流 "
                    # 附上第二流模型架構名稱。
                    "RGB + GoogLeNet 特徵"
                )

                # 呼叫模型管理器擷取第二流特徵並儲存至特徵字典。
                self.features[
                    "rgb_googlenet"
                ] = (
                    # 存取模型管理器並執行第二流前向推論。
                    self.model_manager
                    .extract_second_stream_feature(
                        # 傳入前處理後的彩色影像張量。
                        rgb_tensor
                    )
                )

            # 若勾選第三流則更新狀態並使用 VGG16 擷取梯度影像特徵。
            if selected_streams[
                "gradient_vgg16"
            ]:
                # 更新狀態列提示正在擷取第三流特徵。
                self.update_status(
                    # 顯示正在擷取第三流的進度前綴。
                    "正在擷取第三流 "
                    # 附上第三流模型架構名稱。
                    "Gradient + VGG16 特徵"
                )

                # 呼叫模型管理器擷取第三流特徵並儲存至特徵字典。
                self.features[
                    "gradient_vgg16"
                ] = (
                    # 存取模型管理器並執行第三流前向推論。
                    self.model_manager
                    .extract_third_stream_feature(
                        # 傳入前處理後的梯度影像張量。
                        gradient_tensor
                    )
                )

            # 更新狀態列顯示本次完成擷取的特徵流摘要訊息。
            self.update_status(
                self.build_extraction_summary()
            )

            # 將最新擷取的特徵張量傳遞給特徵圖視圖進行刷新顯示。
            self.refresh_feature_map_view()

        # 若在圖片載入或模型推論期間發生任何例外則顯示失敗訊息。
        except Exception as error:
            # 在狀態列顯示包含具體錯誤原因的提示文字。
            self.update_status(
                f"特徵擷取失敗：{error}"
            )

        # 無論成功或失敗皆解除執行中鎖定並更新面板按鈕可用狀態。
        finally:
            # 將執行狀態旗標還原為 False。
            self.set_running_state(False)
            # 根據最新特徵狀態重新計算各按鈕啟用權限。
            self.update_button_states()

    # 定義同時擷取三路特徵並依選定方法執行特徵融合的方法。
    def handle_fusion(self):
        # 方法文件字串說明控制器直接委派模型管理器完成驗證與融合運算。
        """
        直接呼叫 Model Manager 的 extract_fused_feature()。

        Controller 不自行執行：
- 三流 shape 驗證
- FeatureFusionModel.forward()
- Wavelet Fusion
        """

        # 若目前已有任務正在執行則直接返回避免重複操作。
        if self.is_running:
            return

        # 從控制面板取得使用者目前選擇的融合方法顯示文字。
        fusion_method_text = (
            # 存取控制面板並讀取融合方法選項。
            self.view.multistream_panel
            .get_fusion_method()
        )

        # 若使用者尚未選擇任何融合方法則提示並中止融合流程。
        if fusion_method_text == "None":
            # 在狀態列顯示請先選擇融合方法的提示訊息。
            self.update_status(
                "請先選擇融合方法"
            )
            return

        # 嘗試載入雙模態圖片並執行三流特徵擷取與融合。
        try:
            # 鎖定介面控制項並標記為執行中狀態。
            self.set_running_state(True)

            # 取得彩色影像與梯度影像的檔案路徑。
            rgb_path, gradient_path = (
                self.get_input_paths()
            )

            # 驗證彩色影像檔案路徑存在且有效。
            self.validate_image_path(
                # 傳入彩色影像路徑。
                rgb_path,
                # 傳入彩色影像名稱標籤。
                "RGB 圖片",
            )

            # 驗證梯度影像檔案路徑存在且有效。
            self.validate_image_path(
                # 傳入梯度影像路徑。
                gradient_path,
                # 傳入梯度影像名稱標籤。
                "Gradient 圖片",
            )

            # 更新狀態列提示正在載入三流所需輸入圖片。
            self.update_status(
                "正在載入三流輸入圖片"
            )

            # 讀取並轉換彩色影像為標準化批次張量。
            rgb_tensor = (
                # 存取模型管理器並載入彩色圖片張量。
                self.model_manager
                .load_image_as_tensor(
                    # 傳入彩色影像路徑。
                    rgb_path
                )
            )

            # 讀取並轉換梯度影像為標準化批次張量。
            gradient_tensor = (
                # 存取模型管理器並載入梯度圖片張量。
                self.model_manager
                .load_image_as_tensor(
                    # 傳入梯度影像路徑。
                    gradient_path
                )
            )

            # 將面板選擇的融合方法套用至模型管理器的融合模型屬性。
            self.set_model_fusion_method(
                fusion_method_text
            )

            # 更新狀態列提示正在執行指定的三流融合演算法。
            self.update_status(
                # 顯示正在執行三流的提示前綴。
                f"正在執行三流 "
                # 附上使用者選擇的融合方法名稱。
                f"{fusion_method_text}"
            )

            # 呼叫模型管理器執行三流特徵擷取、形狀驗證與融合運算。
            outputs = (
                # 存取模型管理器並呼叫三流融合方法。
                self.model_manager
                .extract_fused_feature(
                    # 傳入彩色影像張量。
                    rgb_tensor=rgb_tensor,
                    # 傳入梯度影像張量。
                    gradient_tensor=(
                        gradient_tensor
                    ),
                )
            )

            # 將回傳的三路個別特徵與融合後特徵更新至控制器字典中。
            self.features.update(
                outputs
            )

            # 刷新特徵圖顯示視圖並預設切換選取融合後的特徵圖。
            self.refresh_feature_map_view(
                selected_key="fused_feature"
            )

            # 取得最終融合特徵張量的維度形狀元組。
            fused_shape = tuple(
                # 存取特徵字典中的融合特徵張量並讀取 shape 屬性。
                self.features[
                    "fused_feature"
                ].shape
            )

            # 更新狀態列顯示融合完成訊息與最終輸出張量形狀。
            self.update_status(
                # 顯示融合完成的提示文字。
                "三流特徵融合完成，"
                # 附上輸出張量的維度形狀資訊。
                f"輸出 shape：{fused_shape}"
            )

        # 若在圖片讀取、驗證或融合運算過程發生例外則顯示錯誤訊息。
        except Exception as error:
            # 在狀態列顯示特徵融合失敗與具體異常原因。
            self.update_status(
                f"特徵融合失敗：{error}"
            )

        # 無論融合是否成功皆解除執行中狀態並更新面板按鈕可用性。
        finally:
            # 將執行狀態旗標重設為 False。
            self.set_running_state(False)
            # 更新各控制按鈕的啟用狀態。
            self.update_button_states()

    # 定義將介面選單文字轉換並更新至融合模型方法屬性的方法。
    def set_model_fusion_method(
        self,
        # 接收下拉選單中顯示的融合方法名稱字串。
        fusion_method_text,
    ):
        # 方法文件字串說明僅修改既有融合模型的列舉屬性而不重建實例。
        """
        不重新建立 FeatureFusionModel。

        只修改 Manager 既有
        feature_fusion_model 的 method。
        """

        # 定義介面顯示文字對應至內部列舉字串值的對照字典。
        method_map = {
            # 將相加融合選項對應至 sum 字串。
            "Sum Fusion": "sum",
            # 將平均融合選項對應至 mean 字串。
            "Mean Fusion": "mean",
            # 將最大值融合選項對應至 maximum 字串。
            "Max Fusion": "maximum",
            # 將小波融合選項對應至 wavelet 字串。
            "Wavelet Fusion": "wavelet",
        }

        # 從對照字典查詢對應的內部方法字串值。
        method_value = method_map.get(
            fusion_method_text
        )

        # 若傳入未定義的融合方法文字則拋出數值錯誤。
        if method_value is None:
            # 拋出包含不支援方法名稱的錯誤訊息。
            raise ValueError(
                f"不支援的融合方法："
                f"{fusion_method_text}"
            )

        # 取得融合模型目前 method 屬性所屬的列舉類別型別。
        method_type = type(
            # 存取模型管理器內融合模型的 method 屬性。
            self.model_manager
            .feature_fusion_model
            .method
        )

        # 將字串值轉換為對應列舉實例並更新融合模型的 method 屬性。
        self.model_manager.feature_fusion_model.method = (
            # 使用列舉型別建構對應的融合方法列舉成員。
            method_type(
                method_value
            )
        )

    # 定義手動觸發更新特徵圖視覺化顯示元件的方法。
    def handle_visualize_features(self):
        # 若控制器內尚未保存任何有效特徵張量則提示並返回。
        if not self.has_any_feature():
            # 在狀態列顯示目前沒有可視覺化特徵的提示。
            self.update_status(
                "目前沒有可視覺化的特徵"
            )
            return

        # 將目前保存的所有特徵張量重新傳送至特徵圖顯示視圖。
        self.refresh_feature_map_view()

        # 更新狀態列顯示特徵圖顯示已更新的確認訊息。
        self.update_status(
            "特徵圖顯示已更新"
        )

    # 定義篩選非空特徵張量並更新特徵圖顯示視圖的方法。
    def refresh_feature_map_view(
        self,
        # 接收可選的預設選取特徵鍵名預設為 None。
        selected_key=None,
    ):
        # 過濾出特徵字典中值不為 None 的已就緒特徵張量。
        ready_features = {
            # 保留非空特徵的鍵名與對應張量。
            key: feature
            # 走訪特徵字典中的所有鍵值對。
            for key, feature
            in self.features.items()
            # 僅保留已經計算完成的非空特徵張量。
            if feature is not None
        }

        # 將所有已就緒的特徵張量字典設定至特徵圖顯示視圖中。
        self.view.feature_map_view.set_features(
            ready_features
        )

        # 若有指定預設顯示的特徵鍵名則切換視圖選取該項特徵。
        if selected_key is not None:
            # 通知特徵圖視圖選取並呈現指定鍵名的特徵圖。
            self.view.feature_map_view.select_feature(
                selected_key
            )

    # 定義根據已完成的特徵張量組合狀態列摘要提示文字的方法。
    def build_extraction_summary(self):
        # 初始化記錄已完成擷取的特徵流名稱清單。
        completed = []

        # 若第一流特徵已存在則將第一流加入完成清單。
        if self.features[
            "rgb_vgg16"
        ] is not None:
            # 加入第一流名稱標籤。
            completed.append(
                "第一流"
            )

        # 若第二流特徵已存在則將第二流加入完成清單。
        if self.features[
            "rgb_googlenet"
        ] is not None:
            # 加入第二流名稱標籤。
            completed.append(
                "第二流"
            )

        # 若第三流特徵已存在則將第三流加入完成清單。
        if self.features[
            "gradient_vgg16"
        ] is not None:
            # 加入第三流名稱標籤。
            completed.append(
                "第三流"
            )

        # 若清單為空表示未產生任何特徵則回傳對應提示。
        if not completed:
            return "未產生任何特徵"

        # 使用頓號串接所有已完成的特徵流名稱並回傳摘要字串。
        return (
            # 組合特徵擷取完成前綴文字。
            "特徵擷取完成："
            # 以頓號連接各已完成的流名稱。
            + "、".join(completed)
        )

    # 定義回應融合方法下拉選單選項變更並刷新按鈕狀態的方法。
    def handle_fusion_method_changed(
        self,
        # 接收選單變更後的新文字參數但此處未使用。
        _text,
    ):
        # 根據新的融合方法選項重新更新面板按鈕可用狀態。
        self.update_button_states()

    # 定義同步更新控制器與操作面板執行狀態的方法。
    def set_running_state(
        self,
        # 接收代表是否正在執行任務的布林值。
        is_running,
    ):
        # 更新控制器內部的執行狀態旗標。
        self.is_running = is_running

        # 同步通知多流控制面板切換介面控制項的啟用狀態。
        self.view.multistream_panel.set_running_state(
            is_running
        )

    # 定義依據目前執行狀態、可用特徵與融合選項更新按鈕啟用權限的方法。
    def update_button_states(self):
        # 取得多流控制面板元件參考。
        panel = self.view.multistream_panel

        # 僅在已有任一特徵且非執行中狀態時啟用視覺化特徵按鈕。
        panel.visualize_feature_btn.setEnabled(
            # 確認至少有一路特徵可供顯示。
            self.has_any_feature()
            # 且目前沒有正在執行的背景任務。
            and not self.is_running
        )

        # 檢查使用者是否已在下拉選單中選擇有效融合方法。
        fusion_method_selected = (
            # 確認所選融合方法不等於預設的 None 選項。
            panel.get_fusion_method()
            != "None"
        )

        # 僅在已選擇融合方法且非執行中狀態時啟用執行融合按鈕。
        panel.fusion_btn.setEnabled(
            # 確認已選擇有效的融合演算法。
            fusion_method_selected
            # 且目前沒有正在執行的背景任務。
            and not self.is_running
        )

    # 定義呼叫視圖方法以在研究頁面狀態列顯示最新訊息的方法。
    def update_status(
        self,
        # 接收欲顯示於狀態列的提示訊息字串。
        message,
    ):
        # 呼叫視圖的狀態更新介面顯示訊息文字。
        self.view.update_stream_status(
            message
        )

    # 定義檢查特徵字典中是否至少包含一個非空特徵張量的方法。
    def has_any_feature(self):
        # 若特徵字典任一鍵對應的值不為 None 則回傳 True。
        return any(
            # 檢查特徵張量是否非空。
            feature is not None
            # 走訪特徵字典中的所有張量值。
            for feature in self.features.values()
        )

    # 定義清空快取的特徵張量並視需要清除視圖顯示內容的方法。
    def clear_features(
        self,
        # 接收是否同時清空特徵圖顯示視圖的布林旗標預設為 False。
        clear_view=False,
    ):
        # 走訪特徵字典所有鍵名並將對應值重設為 None 以釋放參考。
        for key in self.features:
            self.features[key] = None

        # 若指定同步清除畫面則呼叫特徵圖視圖的清空方法。
        if clear_view:
            self.view.feature_map_view.clear()

    # 定義在關閉研究頁面時清理特徵資料並釋放 CUDA 快取記憶體的方法。
    def shutdown(self):
        # 清除所有快取的特徵張量並同步清空特徵圖視圖。
        self.clear_features(
            clear_view=True
        )

        # 若系統支援且已啟用 CUDA 則清空未使用的顯示卡快取記憶體。
        if torch.cuda.is_available():
            torch.cuda.empty_cache()