import matplotlib.colors as mcolors
import sys
import numpy as np
import open3d as o3d
import win32gui
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QComboBox, QPushButton,
                             QFileDialog, QGroupBox, QCheckBox, QTextEdit, QMessageBox)
from PyQt5.QtCore import QObject, QThread
# from PySide2 import QtWidgets, QtGui, QtCore

from PyQt5.QtGui import QWindow
from PyQt5.QtCore import Qt, QTimer
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.signal import savgol_filter
# matplotlib支持中文
import matplotlib
from datetime import datetime

matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from process import process_spec2

DIST_THRESHHOLD = 10

wavelengths = np.array([387.014893, 389.312164, 391.606842, 393.898926, 396.188446, 398.475403, 400.759888, 403.041870, 405.321381, 407.598480, 409.873138, 412.145386, 414.415283, 416.682831, 418.948029, 421.210968, 423.471588, 425.729980, 427.986115, 429.856934, 432.064880, 434.592041,
                        436.957367, 439.223145, 441.467560, 443.748779, 446.052704, 448.307098, 450.491760, 452.695526, 454.928497, 457.153137, 459.341949, 461.537720, 463.765045, 466.024536, 468.249847, 470.467560, 472.680969, 474.909546, 477.133728, 479.338531, 481.526855, 483.728912, 485.960541, 488.213501, 490.450256, 492.675781, 494.889038,
                        497.106445, 499.322540, 501.511871, 503.687836, 505.840973, 507.994385, 510.142151, 512.307617, 514.478882, 516.663757, 518.824341, 520.988098, 523.147827, 525.332886, 527.516724, 529.698486, 531.852539, 534.007141, 536.167297, 538.351257, 540.553467, 542.751221, 544.952271, 547.151855,
                        549.326599, 551.502136, 553.666504, 555.814697, 557.959900, 560.092651, 562.223755, 564.355957, 566.498352, 568.648010, 570.780151, 572.897644, 575.034668, 577.180908, 579.337402, 581.493164, 583.629150, 585.759583, 587.908081, 590.052917, 592.205444, 594.371887, 596.550354, 598.728149,
                        600.888306, 603.033752, 605.164673, 607.300598, 609.424866, 611.531860, 613.634827, 615.768188, 617.893188, 619.996582, 622.118896, 624.257629, 626.390198, 628.515442, 630.645386, 632.759766, 634.886902, 637.015259, 639.133911, 641.268433, 643.401184, 645.538025, 647.702759, 649.877686,
                        652.020996, 654.157471, 656.270081, 658.384888, 660.491272, 662.583313, 664.691223, 666.800171, 668.914429, 671.019348, 673.105469, 675.217896, 677.338501, 679.450317, 681.559998, 683.660034, 685.756470, 687.865662, 689.987854, 692.107361, 694.239197, 696.378540, 698.513733, 700.650818,
                        702.767822, 704.933044, 707.057190, 709.150757, 711.233887, 713.305664, 715.392334, 717.486938, 719.583374, 721.678772, 723.777893, 725.868652, 727.975342, 730.085327, 732.193787, 734.295471, 736.396179, 738.487000, 740.598755, 742.725220, 744.853516, 746.999390, 749.156311, 751.286499,
                        753.426331, 755.567505, 757.672180, 759.749451, 761.827271, 763.912598, 765.982971, 768.051208, 770.130310, 772.222778, 774.322449, 776.411499, 778.496704, 780.601196, 782.699951, 784.798218, 786.880554, 788.958130, 791.059082, 793.177246, 795.326111, 797.447021, 799.580383, 801.710022,
                        803.826904, 805.919739, 807.983765, 810.058105, 812.145508, 814.200134, 816.265198, 818.339966, 820.415283, 822.497681, 824.568420, 826.651062, 828.746460, 830.836548, 832.918396, 834.993835, 837.066223, 839.159729, 841.279968, 843.405518, 845.532410, 847.661682, 849.787048, 851.892578,
                        853.966370, 856.059021, 858.136597, 860.198425, 862.255737, 864.322693, 866.394043, 868.456604, 870.531433, 872.615723, 874.686584, 876.752319, 878.813171, 880.895447, 882.976990, 885.041321, 887.133728, 889.251892, 891.370178, 893.495728, 895.629883, 897.727661, 899.820251, 901.877563,
                        903.963257, 906.011902, 908.053833, 910.104492, 912.185242, 914.261963, 916.328003, 918.380371, 920.436523, 922.513489, 924.548889, 926.607300, 928.671204, 930.752197, 932.815796, 934.924927, 937.025391, 939.160522, 941.255798, 943.384766, 945.452698, 947.495789, 949.576355, 951.625427,
                        953.679993, 955.720032, 957.755188, 959.824036, 961.867493, 963.927673, 966.021667, 968.083374, 970.126160, 972.178345, 974.224243, 976.282104, 978.358276, 980.469238, 982.595093, 984.735840, 986.813354, 988.893982, 991.009827, 993.030945, 995.104065, 997.091614, 999.137329, 1001.158997,
                        1003.239502, 1005.193481, 1007.243835, 1009.293335, 1011.341919, 1013.389648, 1015.436462, 1017.482422, 1019.527405, 1021.571411, 1023.614502
                        ])
# 生成10种颜色
l_colors = list(mcolors.TABLEAU_COLORS.values())  # Tableau调色板
l_colors_rgb = [mcolors.to_rgb(c) for c in l_colors][:10]
# l_colors_rgb = np.array((np.array(l_colors_rgb)*255), dtype=int)

RADIUS = 10

class Worker(QObject):
    def run(self, vis):
        vis.run()
        vis.destroy_window()
        return True


class Open3DWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.current_geometry = None

        self.vis = o3d.visualization.VisualizerWithEditing()
        o3d.visualization.RenderOption.point_color_option = "Color"
        self.vis.register_animation_callback(self.anim_callback)
        self.vis.create_window(width=600, height=500, visible=False)
        opt = self.vis.get_render_option()
        opt.background_color = np.asarray([0.0, 0.0, 0])
        self.winid = win32gui.FindWindow('GLFW30', None)
        self.sub_window = QWindow.fromWinId(self.winid)
        self.displayer = QWidget.createWindowContainer(self.sub_window)

        self.thread = QThread()
        self.worker = Worker()
        self.thread.started.connect(lambda: self.worker.run(self.vis))
        self.thread.start()

        # 使用 QTimer 定期更新 Open3D 视图
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_vis)
        self.timer.start(50)  # 20 FPS
        self.data = []
        self.select_points = []
        self.last_pts = []

    def anim_callback(self, vis):
        # 获取选中的点
        current_pts = vis.get_picked_points()  # 获取选中的点
        if current_pts != self.last_pts:
            is_add = len(current_pts) > len(self.last_pts)
            self.last_pts = current_pts
            if current_pts == []:
                self.parent().clear_spectrum([], [])
            if is_add:
                if len(self.select_points) == 10:
                    # TODO 弹窗提示选点过多
                    self.parent().show_log('不能超过10个点')
                    return True
                self.select_points.append(current_pts[-1])
            else:
                self.select_points.pop()
            # if len(current_pts) > 0 and current_pts[-1] >= len(self.data):
            #     print('没有找到选中的点')
            #     return True
            colors = np.asarray(self.pcd.colors)
            for i, pt in enumerate(self.select_points):
                target_point = self.data[pt][:3]
                [k, idx, _] = self.pcd_tree.search_radius_vector_3d(
                    target_point, RADIUS)
                colors[idx[1:], :] = l_colors_rgb[i]
            pt = self.data[current_pts[-1]]
            self.pcd.colors = o3d.utility.Vector3dVector(colors)
            self.vis.update_geometry(self.pcd)
            # self.vis.clear_geometries()
            # self.vis.add_geometry(self.pcd)
            # 获取选中点的光谱和距离
            spec, dist = pt[10:], pt[6]
            # if dist > DIST_THRESHHOLD:
            #     self.parent().show_log('未找到精准匹配点')
            #     return True
            self.parent().update_spectrum_plot(spec, dist, is_add)
            # self.update_vis()
        self.last_pts = current_pts
        # self.vis.run()
        return True

    def load_geometry(self, file_path):
        """加载3D文件"""
        # if self.current_geometry is not None:
        # self.vis.remove_geometry(self.current_geometry)

        skin_pcd = o3d.io.read_point_cloud(r'D:\hongweibin\project\云冈\cut_skin.ply')
        skin_colors = np.asarray(skin_pcd.colors)
        print(skin_colors.shape)
        try:
            if file_path.endswith('.tdhs'):
                data = np.load(file_path)
            else:
                # 弹窗提示格式异常
                print("请选择正确的格式！")
                return False
            pcd = o3d.geometry.PointCloud()
            self.data = data
            colors = data[:, 7:10].copy()
            # for i, p in enumerate(data):
            #     if p[6] < DIST_THRESHHOLD:
            #         colors[i] = p[7:10]  # 使用高光谱生成的rgb颜色
            pcd.points = o3d.utility.Vector3dVector(data[:, :3])
            pcd.colors = o3d.utility.Vector3dVector(colors)
            self.pcd = pcd
            self.pcd_tree = o3d.geometry.KDTreeFlann(pcd)

            self.vis.clear_geometries()          # 清除所有几何体
            self.vis.add_geometry(pcd)
            print("Loaded geometry successfully!")
            self.update_vis()
            self.reset_view()
            return True
        except Exception as e:
            print(f"Error loading file: {e}")
            return False

    def reset_view(self):
        """重置视图"""
        print("Resetting view...")
        # return True
        self.vis.reset_view_point(False)

    def update_vis(self):
        """更新 Open3D 可视化"""
        self.vis.update_renderer()
        self.vis.poll_events()

    def clear_select_pts(self):
        # self.vis.clear_geometries()          # 清除所有几何体
        self.select_points = []
        colors = self.data[:, 3:6].copy()
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
        self.vis.update_geometry(self.pcd)
        self.update_vis()
        # self.vis.clear_geometries()          # 清除所有几何体
        # self.vis.add_geometry(self.pcd)           # 重新添加原始点云（无高亮）
        # self.vis.update_renderer()
    def destroy(self):
        # self.vis.destroy_window()
        self.thread.terminate()
        self.timer.stop()


class SpectrumPlotWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        # 创建 Matplotlib 图形和画布
        self.figure = Figure(figsize=(5, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)

        # 设置布局
        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)

        # 初始化绘图
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlim(400, 930)
        self.ax.set_xlabel('波长(nm)')
        self.ax.set_ylabel('反射率')
        # self.plot_sample_spectrum()
        self.specs = []
        self.pre_smoothing = False
        self.pre_normalized = True

    def plot_spectrum(self, specs, title="光谱曲线"):
        print('--------- update spectrum ---------------')
        """绘制光谱曲线"""
        self.ax.clear()
        specs = specs.copy()
        sub_pos = (wavelengths > 400) & (wavelengths < 930)
        for i, spec in enumerate(specs):
            # 绘制光谱曲线
            spec = self.preprocess_spec(spec)
            self.ax.plot(wavelengths[sub_pos], spec[sub_pos], linewidth=2,
                         label=rf'Point #{i+1}')
        self.ax.legend()
        # 设置图表标题和标签
        self.ax.set_title(title, fontsize=12)
        self.ax.set_xlabel('波长 (nm)', fontsize=10)
        self.ax.set_ylabel('反射率', fontsize=10)
        self.ax.set_xlim(400, 930)
        self.ax.grid(True, linestyle='--', alpha=0.6)

        # 更新画布
        self.canvas.draw()

    def update_spectrum(self, spec, is_add):
        if is_add:
            self.specs.append(spec)
        else:
            self.specs.pop()
        self.plot_spectrum(self.specs)

    def preprocess_spec(self, spec):
        if self.pre_smoothing:
            spec = savgol_filter(spec, 11, 3)
        if self.pre_normalized:
            spec = process_spec2(wavelengths, spec)
        
        return spec

    def update_preprocess(self, normalized, smoothing):
        # print(normalized, smoothing)
        # self.pre_normalized = normalized
        # self.pre_smoothing = smoothing
        # self.plot_spectrum(self.specs)
        return True

    def clear_spectrum(self):
        """清除光谱曲线"""
        self.specs = []
        self.ax.clear()
        self.ax.set_title('光谱曲线', fontsize=12)
        self.ax.set_xlabel('波长 (nm)', fontsize=10)
        self.ax.set_ylabel('反射率', fontsize=10)
        self.ax.set_xlim(400, 930)
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.canvas.draw()


class LogWidget(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMinimumHeight(300)
        self.setStyleSheet("""
            QTextEdit {
                background-color: #f0f0f0;
                border: 1px solid #cccccc;
                font-family: Consolas, Courier New, monospace;
                font-size: 10pt;
            }
        """)

    def add_log(self, message, level="INFO"):
        """添加日志消息"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if level == "INFO":
            colored_level = f'<span style="color: blue;">{level}</span>'
        elif level == "WARNING":
            colored_level = f'<span style="color: orange;">{level}</span>'
        elif level == "ERROR":
            colored_level = f'<span style="color: red;">{level}</span>'
        else:
            colored_level = level

        log_entry = f"[{timestamp}] {colored_level}: {message}<br>"
        self.append(log_entry)
        self.ensureCursorVisible()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("3D高光谱数字化成果展示平台")
        self.setGeometry(100, 100, 1200, 600)

        # 创建主部件和布局
        main_widget = QWidget()
        main_layout = QHBoxLayout(main_widget)

        # 左侧 - Open3D 可视化和文件选择
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # 文件选择器组
        file_group = QGroupBox("文件选择")
        file_layout = QVBoxLayout()

        self.file_label = QLabel("未选择文件")
        self.file_label.setAlignment(Qt.AlignCenter)
        self.file_label.setStyleSheet("QLabel { padding: 10px; }")

        self.load_button = QPushButton("加载3D文件")
        self.load_button.clicked.connect(self.load_file)

        file_layout.addWidget(self.file_label, stretch=1)
        file_layout.addWidget(self.load_button, stretch=1)
        file_group.setLayout(file_layout)

        # Open3D 可视化窗口
        self.open3d_widget = Open3DWidget()

        left_layout.addWidget(file_group)
        left_layout.addWidget(self.open3d_widget.displayer, stretch=6)
        self.open3d_widget.setParent(self)

        main_layout.addWidget(left_panel, stretch=2)

        # 右侧 - 光谱曲线和控制面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        self.spectrum_widget = SpectrumPlotWidget()
        # 添加控制选项
        control_panel = QGroupBox("控制选项")
        control_layout = QVBoxLayout(control_panel)

        # 示例控制选项
        self.btn_clean = QPushButton("清除")
        self.btn_clean.clicked.connect(self.clear_spectrum)
        self.btn_clean.setStyleSheet(
            "QPushButton { background-color: #ff0000; color: #ffffff; }")
        self.cb_normalize = QCheckBox("归一化")
        self.cb_normalize.setChecked(False)
        self.cb_normalize.stateChanged.connect(self.update_preprocess)
        self.cb_normalize.setToolTip("是否对光谱进行归一化处理")
        self.cb_smooth = QCheckBox("平滑")
        self.cb_smooth.setChecked(True)
        self.cb_smooth.stateChanged.connect(self.update_preprocess)

        control_layout.addWidget(self.btn_clean)
        # control_layout.addWidget(QLabel("光谱预处理:"))
        # control_layout.addWidget(self.cb_normalize)
        # control_layout.addWidget(self.cb_smooth)
        # control_layout.addStretch()
# 
        # 光谱曲线图

        right_layout.addWidget(control_panel, stretch=1)
        right_layout.addWidget(self.spectrum_widget, stretch=3)
        self.log_widget = LogWidget()
        right_layout.addWidget(self.log_widget)
        main_layout.addWidget(right_panel, stretch=1)

        self.setCentralWidget(main_widget)

    def update_preprocess(self):
        is_normalize = self.cb_normalize.isChecked()
        is_smooth = self.cb_smooth.isChecked()
        self.spectrum_widget.update_preprocess(is_normalize, is_smooth)

    def load_file(self):
        """加载3D文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开3D文件", "",
            "3D Files (*.tdhs);;All Files (*)"
        )

        if file_path:
            self.file_label.setText(f"已选择: {file_path.split('/')[-1]}")
            self.open3d_widget.load_geometry(file_path)
            self.show_log(f"成功加载3D文件: {file_path}")

    def show_log(self, msg):
        self.log_widget.add_log(msg)

    def clear_spectrum(self):
        """清除光谱曲线"""
        self.spectrum_widget.clear_spectrum()
        self.open3d_widget.clear_select_pts()
        self.show_log("光谱曲线已清除")

    def update_spectrum_plot(self, specs, dists, is_add):
        """根据文件类型生成不同的光谱"""
        self.spectrum_widget.update_spectrum(specs, is_add)
        self.show_log("更新光谱曲线")

    def closeEvent(self, event):
        print('close event triggered')
        reply = QMessageBox.question(self, '提示',
                                     "确定要退出程序?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.open3d_widget.destroy()
            self.open3d_widget.close()
            self.spectrum_widget.close()
            event.accept()  # 接受关闭事件，窗口关闭
        else:
            event.ignore()  # 忽略关闭事件，窗口保持打开
        # return super().closeEvent(a0)
    


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon('gx.ico'))

    # 初始化 Open3D
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Debug)

    window = MainWindow()
    window.show()

    sys.exit(app.exec_())
