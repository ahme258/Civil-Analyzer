import os
import io
import base64

# مهم قبل matplotlib حتى لا تصير مشاكل على السيرفر
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import flet as ft
import numpy as np
import matplotlib
matplotlib.use("agg")

import matplotlib.pyplot as plt

# حل مشكلة الخطوط على Railway
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# الدوال الهندسية
# ==========================================
def beam_element_stiffness(E, I, L):
    k = (E * I) / (L ** 3)
    return k * np.array([
        [12,   6 * L,     -12,  6 * L],
        [6 * L,  4 * L ** 2,  -6 * L, 2 * L ** 2],
        [-12,  -6 * L,    12,   -6 * L],
        [6 * L,  2 * L ** 2,  -6 * L, 4 * L ** 2]
    ])


def get_udl_equivalent_forces(w, L):
    return np.array([
        -w * L / 2,
        -w * L ** 2 / 12,
        -w * L / 2,
        w * L ** 2 / 12
    ])


# ==========================================
# التطبيق الرئيسي
# ==========================================
def main(page: ft.Page):
    page.title = "الحزمة الإنشائية الشاملة - المهندس أحمد لطيف"
    page.theme_mode = ft.ThemeMode.LIGHT
    page.bgcolor = "#F4F6F9"
    page.padding = 0

    current_result = {"title": "", "text": "", "img_b64": ""}

    input_style = {
        "border_radius": 8,
        "border_color": "#E2E8F0",
        "focused_border_color": "#3B82F6",
        "text_size": 13,
        "label_style": ft.TextStyle(color="#64748B", size=12),
        "content_padding": 10,
        "bgcolor": "white"
    }

    def create_card(title, icon_name, content_col, extra_control=None):
        header_row = [
            ft.Icon(icon_name, color="#3B82F6"),
            ft.Text(title, weight="bold", size=15, color="#1E293B")
        ]

        if extra_control:
            header_row.insert(0, extra_control)

        return ft.Container(
            content=ft.Column([
                ft.Row(
                    header_row,
                    alignment=ft.MainAxisAlignment.END if not extra_control else ft.MainAxisAlignment.SPACE_BETWEEN
                ),
                ft.Divider(color="#E2E8F0", height=1),
                content_col
            ]),
            bgcolor="white",
            padding=20,
            border_radius=12,
            border=ft.border.all(1, "#E2E8F0"),
            margin=ft.margin.only(bottom=15)
        )

    # ==========================================
    # سجل التقارير
    # ==========================================
    reports_history_list = ft.ListView(expand=True, spacing=15, auto_scroll=False)

    reports_content = ft.Column([
        ft.Row([
            ft.Icon("history", color="#3B82F6", size=30),
            ft.Text("سجل التحليلات المحفوظة", size=20, weight="bold", color="#1E293B")
        ]),
        ft.Divider(color="#E2E8F0"),
        reports_history_list
    ], expand=True, visible=False)

    def save_current_analysis(e):
        if not current_result["text"]:
            page.snack_bar = ft.SnackBar(
                ft.Text("لا يوجد تحليل حالي لحفظه!"),
                bgcolor="red"
            )
            page.snack_bar.open = True
            page.update()
            return

        history_card = ft.Card(
            elevation=2,
            content=ft.Container(
                padding=20,
                bgcolor="white",
                content=ft.Column([
                    ft.Text(
                        current_result["title"],
                        weight="bold",
                        color="#1565C0",
                        size=16
                    ),
                    ft.Divider(color="#E2E8F0"),
                    ft.Row([
                        ft.TextField(
                            value=current_result["text"],
                            multiline=True,
                            read_only=True,
                            expand=1,
                            text_size=12,
                            border_color="transparent",
                            bgcolor="#F8FAFC"
                        ),
                        ft.Image(
                            src=f"data:image/png;base64,{current_result['img_b64']}",
                            expand=2,
                            fit="contain"
                        )
                    ], vertical_alignment=ft.CrossAxisAlignment.START)
                ])
            )
        )

        reports_history_list.controls.insert(0, history_card)

        page.snack_bar = ft.SnackBar(
            ft.Text("تم حفظ التحليل في السجل بنجاح!"),
            bgcolor="#16A34A"
        )
        page.snack_bar.open = True
        page.update()

    btn_save_beam = ft.ElevatedButton(
        "حفظ في السجل",
        icon="save",
        on_click=save_current_analysis,
        bgcolor="#16A34A",
        color="white"
    )

    btn_save_truss = ft.ElevatedButton(
        "حفظ في السجل",
        icon="save",
        on_click=save_current_analysis,
        bgcolor="#16A34A",
        color="white"
    )

    # ==========================================
    # قسم العتبات
    # ==========================================
    b_L_input = ft.TextField(label="طول العتبة الكلي (m)", value="16", expand=1, **input_style)
    b_E_input = ft.TextField(label="E (GPa)", value="200", expand=1, **input_style)
    b_I_input = ft.TextField(label="I (10^6 mm^4)", value="500", expand=1, **input_style)
    b_adv_row = ft.Row([b_E_input, b_I_input], visible=False)

    b_supports = {}

    b_s_type = ft.Dropdown(
        label="نوع المسند",
        options=[
            ft.dropdown.Option("Fixed"),
            ft.dropdown.Option("Pinned"),
            ft.dropdown.Option("Roller")
        ],
        value="Pinned",
        width=150,
        **input_style
    )

    b_s_pos = ft.TextField(label="المكان (m)", value="0", width=100, **input_style)
    b_supports_text = ft.Text("المساند المضافة: لا يوجد", size=12, color="grey")

    def b_update_supports_text():
        if b_supports:
            b_supports_text.value = "المساند: " + ", ".join(
                [f"{v} ({k}m)" for k, v in b_supports.items()]
            )
        else:
            b_supports_text.value = "المساند المضافة: لا يوجد"

    def b_add_support(e):
        try:
            pos = float(b_s_pos.value)
            b_supports[pos] = b_s_type.value
            b_update_supports_text()
            page.update()
        except Exception:
            pass

    def b_del_support(e):
        try:
            pos = float(b_s_pos.value)
            if pos in b_supports:
                del b_supports[pos]
            b_update_supports_text()
            page.update()
        except Exception:
            pass

    b_hinge_type = ft.Dropdown(
        label="مفصل داخلي",
        options=[
            ft.dropdown.Option("None"),
            ft.dropdown.Option("Yes")
        ],
        value="None",
        expand=1,
        **input_style
    )

    b_hinge_pos = ft.TextField(label="مكانه (m)", value="4", expand=1, **input_style)

    b_P_input = ft.TextField(label="حمل نقطي (kN)", value="100", expand=1, **input_style)
    b_A_input = ft.TextField(label="مكانه (m)", value="4", expand=1, **input_style)
    b_Angle_input = ft.TextField(label="زاوية (deg)", value="90", expand=1, **input_style)

    b_W_input = ft.TextField(label="حمل موزع (kN/m)", value="0", expand=1, **input_style)
    b_W_start_input = ft.TextField(label="البداية (m)", value="0", expand=1, **input_style)
    b_W_end_input = ft.TextField(label="النهاية (m)", value="16", expand=1, **input_style)

    b_report_area = ft.TextField(
        multiline=True,
        read_only=True,
        min_lines=15,
        text_size=13,
        border_color="#3B82F6",
        bgcolor="#F8FAFC",
        label="التقرير الهندسي",
        expand=1
    )

    b_chart_container = ft.Container(
        padding=10,
        expand=2,
        content=ft.Text("المخططات ستظهر هنا بعد التحليل", color="#64748B")
    )

    def toggle_beam_mode(mode):
        is_adv = (mode == "advanced")
        b_adv_row.visible = is_adv

        btn_normal.bgcolor = "#EBF8FF" if not is_adv else "white"
        btn_normal.border = ft.border.all(2, "#3B82F6") if not is_adv else ft.border.all(1, "#E2E8F0")

        btn_adv.bgcolor = "#EBF8FF" if is_adv else "white"
        btn_adv.border = ft.border.all(2, "#3B82F6") if is_adv else ft.border.all(1, "#E2E8F0")

        page.update()

    btn_normal = ft.Container(
        content=ft.Row([
            ft.Icon("show_chart", color="#3B82F6"),
            ft.Text("تحليل طبيعي", color="#1E293B", size=13, weight="bold")
        ], alignment=ft.MainAxisAlignment.CENTER),
        expand=1,
        bgcolor="#EBF8FF",
        border=ft.border.all(2, "#3B82F6"),
        border_radius=8,
        padding=10,
        ink=True,
        on_click=lambda e: toggle_beam_mode("normal")
    )

    btn_adv = ft.Container(
        content=ft.Row([
            ft.Icon("tune", color="#64748B"),
            ft.Text("تحليل متقدم", color="#1E293B", size=13, weight="bold")
        ], alignment=ft.MainAxisAlignment.CENTER),
        expand=1,
        bgcolor="white",
        border=ft.border.all(1, "#E2E8F0"),
        border_radius=8,
        padding=10,
        ink=True,
        on_click=lambda e: toggle_beam_mode("advanced")
    )

    def run_beam_analysis(e):
        try:
            b_report_area.value = "جاري التحليل والرسم..."
            page.update()

            E = float(b_E_input.value) * 1e6
            I = float(b_I_input.value) * 1e-6
            L = float(b_L_input.value)

            if L <= 0:
                raise ValueError("طول العتبة يجب أن يكون أكبر من صفر")

            P_total = float(b_P_input.value)
            a = float(b_A_input.value)
            angle_rad = np.radians(float(b_Angle_input.value))

            P_y = P_total * np.sin(angle_rad)
            P_x = P_total * np.cos(angle_rad)

            w = float(b_W_input.value)
            w_start = float(b_W_start_input.value)
            w_end = float(b_W_end_input.value)

            has_hinge = (b_hinge_type.value == "Yes")
            h_pos = float(b_hinge_pos.value) if has_hinge else -1

            if not b_supports:
                raise ValueError("يجب إضافة مساند قبل التحليل")

            num_elements = 200
            L_e = L / num_elements

            h_node = int(round(h_pos / L_e)) if (has_hinge and 0 < h_pos < L) else -1

            total_dofs = (num_elements + 1) * 2 + 1 if h_node != -1 else (num_elements + 1) * 2
            extra_dof = (num_elements + 1) * 2

            K_global = np.zeros((total_dofs, total_dofs))
            F_global = np.zeros(total_dofs)
            F_fixed_end = np.zeros(total_dofs)

            K_elem = beam_element_stiffness(E, I, L_e)

            for i in range(num_elements):
                dofs = [i * 2, i * 2 + 1, (i + 1) * 2, (i + 1) * 2 + 1]

                if has_hinge and i == h_node:
                    dofs[1] = extra_dof

                for r in range(4):
                    for c in range(4):
                        K_global[dofs[r], dofs[c]] += K_elem[r, c]

                xc = (i + 0.5) * L_e
                if w_start <= xc <= w_end:
                    f_udl = get_udl_equivalent_forces(w, L_e)
                    for r in range(4):
                        F_global[dofs[r]] += f_udl[r]
                        F_fixed_end[dofs[r]] += f_udl[r]

            p_node = min(int(round(a / L_e)), num_elements)
            F_global[p_node * 2] -= P_y
            F_fixed_end[p_node * 2] -= P_y

            prescribed_dofs = {}

            for pos, stype in b_supports.items():
                node = int(round(pos / L_e))
                node = max(0, min(node, num_elements))

                prescribed_dofs[node * 2] = 0.0

                if stype == "Fixed":
                    prescribed_dofs[node * 2 + 1] = 0.0

            all_dofs = np.arange(total_dofs)
            s_dofs = np.array(list(prescribed_dofs.keys()), dtype=int)
            f_dofs = np.setdiff1d(all_dofs, s_dofs)

            Us = np.array([prescribed_dofs[d] for d in s_dofs])

            Uf = np.linalg.solve(
                K_global[np.ix_(f_dofs, f_dofs)],
                F_global[f_dofs] - K_global[np.ix_(f_dofs, s_dofs)] @ Us
            )

            U = np.zeros(total_dofs)
            U[f_dofs] = Uf
            U[s_dofs] = Us

            Reactions = K_global @ U - F_fixed_end

            res_str = "المهندس أحمد لطيف - تقرير العتبة:\n"
            res_str += "=" * 45 + "\n\n"
            res_str += "🔹 1. ردود الأفعال (Reactions):\n"

            for pos, stype in b_supports.items():
                node = int(round(pos / L_e))
                node = max(0, min(node, num_elements))

                res_str += f"مسند {stype} عند ({pos} m): رد الفعل = {Reactions[node * 2]:.2f} kN\n"

                if stype == "Fixed":
                    res_str += f"عزم التثبيت = {Reactions[node * 2 + 1]:.2f} kN.m\n"

            if has_hinge and 0 < h_pos < L:
                res_str += f"\n🔗 مفصل داخلي عند {h_pos} m فعال.\n"

            if abs(P_x) > 0.01:
                res_str += f"\n⚠️ قوة أفقية تقريبية: {abs(P_x):.2f} kN\n"

            b_report_area.value = res_str

            # رسم المخططات
            x = np.linspace(0, L, 500)
            V = np.zeros_like(x)
            M = np.zeros_like(x)

            for i in range(num_elements + 1):
                pos = i * L_e
                Ry = Reactions[i * 2]
                Rm = Reactions[i * 2 + 1]

                if abs(Ry) > 1e-4:
                    V += np.where(x >= pos, Ry, 0)
                    M += np.where(x >= pos, Ry * (x - pos), 0)

                if abs(Rm) > 1e-4:
                    M += np.where(x >= pos, -Rm, 0)

            if has_hinge and 0 < h_pos < L and abs(Reactions[extra_dof]) > 1e-4:
                M += np.where(x >= h_pos, -Reactions[extra_dof], 0)

            V += np.where(x >= a, -P_y, 0)
            M += np.where(x >= a, -P_y * (x - a), 0)

            ll = np.clip(x - w_start, 0, w_end - w_start)
            V += -w * ll
            M += -w * ll * (x - (w_start + ll / 2))

            fig, (ax0, ax1, ax2) = plt.subplots(
                3,
                1,
                figsize=(8, 9),
                gridspec_kw={"height_ratios": [1.5, 1.5, 1.5]}
            )

            ax0.plot([0, L], [0, 0], color="#94A3B8", lw=6, zorder=1)

            for pos, stype in b_supports.items():
                if stype == "Fixed":
                    ax0.plot([pos, pos], [-0.5, 0.5], color="#1E293B", lw=4, zorder=2)
                elif stype == "Pinned":
                    ax0.plot(pos, -0.1, marker="^", color="#16A34A", markersize=12, zorder=3)
                elif stype == "Roller":
                    ax0.plot(pos, -0.2, marker="o", color="#16A34A", markersize=10, zorder=3)

            if abs(P_y) > 0.01:
                dy = 1 if P_y > 0 else -1
                ax0.arrow(
                    a,
                    dy * 1.5,
                    0,
                    -dy * 1.0,
                    head_width=L * 0.02,
                    head_length=0.3,
                    fc="#EF4444",
                    ec="#EF4444",
                    zorder=4
                )
                ax0.text(
                    a,
                    dy * 1.8,
                    f"{abs(P_total)} kN",
                    color="#EF4444",
                    ha="center",
                    fontweight="bold"
                )

            if abs(w) > 0.01:
                ax0.plot([w_start, w_end], [1, 1], color="#F59E0B", lw=3, zorder=2)
                ax0.text(
                    (w_start + w_end) / 2,
                    1.2,
                    f"{w} kN/m",
                    color="#F59E0B",
                    ha="center",
                    fontweight="bold"
                )

            ax0.set_title("Engineering Model & Supports", fontweight="bold", color="#1E293B")
            ax0.set_ylim(-2, 3)
            ax0.axis("off")

            ax1.plot(x, V, color="#3B82F6", lw=2)
            ax1.fill_between(x, V, 0, alpha=0.15)
            ax1.set_title("Shear Force Diagram (SFD)", fontweight="bold", color="#1E293B")
            ax1.grid(True, alpha=0.3)

            ax2.plot(x, M, color="#EF4444", lw=2)
            ax2.fill_between(x, M, 0, alpha=0.15)
            ax2.set_title("Bending Moment Diagram (BMD)", fontweight="bold", color="#1E293B")
            ax2.grid(True, alpha=0.3)

            fig.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100)
            plt.close(fig)

            img_b64 = base64.b64encode(buf.getvalue()).decode()

            current_result["title"] = f"تحليل عتبة بطول {L} m"
            current_result["text"] = res_str
            current_result["img_b64"] = img_b64

            b_chart_container.content = ft.Image(
                src=f"data:image/png;base64,{img_b64}",
                fit="contain"
            )

            page.update()

        except Exception as ex:
            b_report_area.value = f"⚠️ حدث خطأ في التحليل:\n{str(ex)}"
            page.update()

    beam_content = ft.Column([
        create_card("نوع التحليل", "settings", ft.Row([btn_normal, btn_adv])),

        create_card(
            "1. الهندسة والمادة",
            "straighten",
            ft.Column([
                ft.Row([b_L_input]),
                b_adv_row
            ])
        ),

        create_card(
            "2. المساند الديناميكية والمفاصل",
            "foundation",
            ft.Column([
                ft.Row([
                    b_s_type,
                    b_s_pos,
                    ft.ElevatedButton(
                        "إضافة",
                        icon="add",
                        on_click=b_add_support,
                        bgcolor="#3B82F6",
                        color="white"
                    ),
                    ft.ElevatedButton(
                        "حذف",
                        icon="delete",
                        on_click=b_del_support,
                        bgcolor="#EF4444",
                        color="white"
                    )
                ]),
                b_supports_text,
                ft.Divider(height=1),
                ft.Row([b_hinge_pos, b_hinge_type])
            ])
        ),

        create_card(
            "3. الأحمال",
            "fitness_center",
            ft.Column([
                ft.Row([b_Angle_input, b_A_input, b_P_input]),
                ft.Row([b_W_end_input, b_W_start_input, b_W_input])
            ])
        ),

        ft.Row([
            ft.ElevatedButton(
                "تشغيل تحليل العتبة",
                icon="play_arrow",
                on_click=run_beam_analysis,
                bgcolor="#3B82F6",
                color="white",
                height=45,
                width=250
            )
        ], alignment=ft.MainAxisAlignment.CENTER),

        create_card(
            "التقرير والنتيجة",
            "analytics",
            ft.Row(
                [b_report_area, b_chart_container],
                vertical_alignment=ft.CrossAxisAlignment.START
            ),
            extra_control=btn_save_beam
        )
    ], scroll="auto", visible=True, expand=True)

    # ==========================================
    # قسم الجملونات
    # ==========================================
    t_nodes = {}
    t_members = []
    t_supports = {}
    t_loads = {}

    t_E_input = ft.TextField(label="E (GPa)", value="200", expand=1, **input_style)
    t_A_input = ft.TextField(label="A (mm²)", value="300", expand=1, **input_style)

    t_node_name_in = ft.TextField(label="اسم العقدة", value="A", width=80, **input_style)
    t_node_x_in = ft.TextField(label="X (m)", value="0", width=80, **input_style)
    t_node_y_in = ft.TextField(label="Y (m)", value="0", width=80, **input_style)
    t_nodes_text = ft.Text("العقد المضافة: لا يوجد", size=12, color="grey")

    t_m_node1 = ft.Dropdown(label="من", width=100, **input_style)
    t_m_node2 = ft.Dropdown(label="إلى", width=100, **input_style)
    t_members_text = ft.Text("الأعضاء المربوطة: لا يوجد", size=12, color="grey")

    t_s_node = ft.Dropdown(label="العقدة", width=100, **input_style)
    t_s_type = ft.Dropdown(
        label="نوع المسند",
        options=[
            ft.dropdown.Option("Pinned"),
            ft.dropdown.Option("Roller Y"),
            ft.dropdown.Option("Roller X")
        ],
        width=150,
        **input_style
    )
    t_supports_text = ft.Text("المساند المثبتة: لا يوجد", size=12, color="grey")

    t_l_node = ft.Dropdown(label="العقدة", width=100, **input_style)
    t_l_fx = ft.TextField(label="Fx (kN)", value="0", width=80, **input_style)
    t_l_fy = ft.TextField(label="Fy (kN)", value="0", width=80, **input_style)
    t_loads_text = ft.Text("الأحمال المسلطة: لا يوجد", size=12, color="grey")

    t_report_area = ft.TextField(
        multiline=True,
        read_only=True,
        min_lines=15,
        text_size=13,
        border_color="#3B82F6",
        bgcolor="#F8FAFC",
        expand=1,
        label="التقرير الهندسي المفصل للترس"
    )

    t_chart_container = ft.Container(
        padding=10,
        expand=2,
        content=ft.Text("مخطط الجملون سيظهر هنا بعد التحليل", color="#64748B")
    )

    def t_update_ui():
        t_nodes_text.value = "العقد: " + ", ".join(
            [f"{k}({v[0]},{v[1]})" for k, v in t_nodes.items()]
        ) if t_nodes else "العقد المضافة: لا يوجد"

        t_members_text.value = "الأعضاء: " + ", ".join(
            [f"{m[0]}-{m[1]}" for m in t_members]
        ) if t_members else "الأعضاء المربوطة: لا يوجد"

        t_supports_text.value = "المساند: " + ", ".join(
            [f"{k}:{v}" for k, v in t_supports.items()]
        ) if t_supports else "المساند المثبتة: لا يوجد"

        t_loads_text.value = "الأحمال: " + ", ".join(
            [f"{k}({v[0]},{v[1]})" for k, v in t_loads.items()]
        ) if t_loads else "الأحمال المسلطة: لا يوجد"

        opts = [ft.dropdown.Option(n) for n in t_nodes.keys()]

        for drop in [t_m_node1, t_m_node2, t_s_node, t_l_node]:
            drop.options = opts

        page.update()

    def t_add_node(e):
        name = t_node_name_in.value.upper().strip()

        try:
            t_nodes[name] = (
                float(t_node_x_in.value),
                float(t_node_y_in.value)
            )

            if len(name) == 1:
                t_node_name_in.value = chr(ord(name) + 1)

            t_node_x_in.value = "0"
            t_node_y_in.value = "0"

            t_update_ui()

        except Exception:
            pass

    def t_del_node(e):
        name = t_node_name_in.value.upper().strip()

        if name in t_nodes:
            del t_nodes[name]

        t_update_ui()

    def t_add_member(e):
        if t_m_node1.value and t_m_node2.value and t_m_node1.value != t_m_node2.value:
            pair = tuple(sorted((t_m_node1.value, t_m_node2.value)))
            if pair not in t_members:
                t_members.append(pair)
            t_update_ui()

    def t_del_member(e):
        if t_m_node1.value and t_m_node2.value:
            pair = tuple(sorted((t_m_node1.value, t_m_node2.value)))
            if pair in t_members:
                t_members.remove(pair)
            t_update_ui()

    def t_add_support(e):
        if t_s_node.value and t_s_type.value:
            t_supports[t_s_node.value] = t_s_type.value
            t_update_ui()

    def t_del_support(e):
        if t_s_node.value in t_supports:
            del t_supports[t_s_node.value]
            t_update_ui()

    def t_add_load(e):
        if t_l_node.value:
            try:
                t_loads[t_l_node.value] = (
                    float(t_l_fx.value),
                    float(t_l_fy.value)
                )
                t_update_ui()
            except Exception:
                pass

    def t_del_load(e):
        if t_l_node.value in t_loads:
            del t_loads[t_l_node.value]
            t_update_ui()

    def t_reset_project(e):
        t_nodes.clear()
        t_members.clear()
        t_supports.clear()
        t_loads.clear()

        t_node_name_in.value = "A"
        t_node_x_in.value = "0"
        t_node_y_in.value = "0"

        t_chart_container.content = ft.Text("مخطط الجملون سيظهر هنا بعد التحليل", color="#64748B")
        t_report_area.value = ""

        t_update_ui()

    def run_truss_analysis(e):
        if not t_nodes or not t_members:
            t_report_area.value = "⚠️ يجب إضافة عقد وأعضاء قبل التحليل."
            page.update()
            return

        try:
            t_report_area.value = "جاري تحليل الجملون والرسم..."
            page.update()

            N = len(t_nodes)
            node_keys = list(t_nodes.keys())
            node_idx = {name: i for i, name in enumerate(node_keys)}

            E = float(t_E_input.value) * 1e9
            A = float(t_A_input.value) * 1e-6

            K = np.zeros((2 * N, 2 * N))
            F = np.zeros(2 * N)

            for m in t_members:
                i = node_idx[m[0]]
                j = node_idx[m[1]]

                x1, y1 = t_nodes[m[0]]
                x2, y2 = t_nodes[m[1]]

                Lm = np.hypot(x2 - x1, y2 - y1)

                if Lm == 0:
                    raise ValueError(f"طول العضو {m[0]}-{m[1]} يساوي صفر")

                c = (x2 - x1) / Lm
                s = (y2 - y1) / Lm

                k_elem = (E * A / Lm) * np.array([
                    [c * c, c * s, -c * c, -c * s],
                    [c * s, s * s, -c * s, -s * s],
                    [-c * c, -c * s, c * c, c * s],
                    [-c * s, -s * s, c * s, s * s]
                ])

                dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]

                for r in range(4):
                    for cc in range(4):
                        K[dofs[r], dofs[cc]] += k_elem[r, cc]

            for n, (fx, fy) in t_loads.items():
                idx = node_idx[n]
                F[2 * idx] += fx * 1000
                F[2 * idx + 1] += fy * 1000

            restrained = []

            for n, stype in t_supports.items():
                idx = node_idx[n]

                if "Pinned" in stype:
                    restrained.extend([2 * idx, 2 * idx + 1])
                elif "Roller Y" in stype:
                    restrained.append(2 * idx + 1)
                elif "Roller X" in stype:
                    restrained.append(2 * idx)

            if not restrained:
                raise ValueError("يجب إضافة مساند للجملون")

            free_dofs = np.setdiff1d(np.arange(2 * N), restrained)

            U = np.zeros(2 * N)
            U[free_dofs] = np.linalg.solve(
                K[np.ix_(free_dofs, free_dofs)],
                F[free_dofs]
            )

            Reactions = K @ U - F

            forces_dict = {}

            res_str = "المهندس أحمد لطيف - تقرير الجملون:\n"
            res_str += "=" * 45 + "\n\n"
            res_str += "🔹 1. ردود الأفعال:\n"

            for n, stype in t_supports.items():
                idx = node_idx[n]
                rx = Reactions[2 * idx] / 1000
                ry = Reactions[2 * idx + 1] / 1000

                if "Pinned" in stype:
                    res_str += f"العقدة {n}: Rx = {rx:.2f} kN, Ry = {ry:.2f} kN\n"
                elif "Roller Y" in stype:
                    res_str += f"العقدة {n}: Ry = {ry:.2f} kN\n"
                elif "Roller X" in stype:
                    res_str += f"العقدة {n}: Rx = {rx:.2f} kN\n"

            res_str += "\n🔹 2. القوى الداخلية:\n"

            for m in t_members:
                i = node_idx[m[0]]
                j = node_idx[m[1]]

                x1, y1 = t_nodes[m[0]]
                x2, y2 = t_nodes[m[1]]

                Lm = np.hypot(x2 - x1, y2 - y1)
                c = (x2 - x1) / Lm
                s = (y2 - y1) / Lm

                u_elem = np.array([
                    U[2 * i],
                    U[2 * i + 1],
                    U[2 * j],
                    U[2 * j + 1]
                ])

                trans = np.array([-c, -s, c, s])
                force = ((E * A / Lm) * np.dot(trans, u_elem)) / 1000

                forces_dict[m] = force

                ftype = "(T شد)" if force > 0.01 else ("(C ضغط)" if force < -0.01 else "Zero")
                res_str += f"{m[0]}-{m[1]} = {abs(force):.2f} kN {ftype}\n"

            res_str += "\n🔹 3. الإزاحات:\n"

            for name in node_keys:
                idx = node_idx[name]
                dx = U[2 * idx] * 1000
                dy = U[2 * idx + 1] * 1000

                if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                    res_str += f"العقدة {name}: Δx = {dx:.3f} mm, Δy = {dy:.3f} mm\n"

            t_report_area.value = res_str

            max_dim = max(
                max(abs(pos[0]), abs(pos[1])) for pos in t_nodes.values()
            ) if t_nodes else 10

            s_scale = max_dim * 0.1 if max_dim > 0 else 1.0

            fig, ax = plt.subplots(figsize=(8, 6))

            for m in t_members:
                p1 = t_nodes[m[0]]
                p2 = t_nodes[m[1]]
                f_val = forces_dict.get(m, 0)

                color = "#3B82F6" if f_val >= 0 else "#EF4444"
                color = "#94A3B8" if abs(f_val) < 0.1 else color

                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    color=color,
                    lw=3,
                    zorder=1
                )

                ax.text(
                    (p1[0] + p2[0]) / 2,
                    (p1[1] + p2[1]) / 2,
                    f"{abs(f_val):.1f}",
                    color=color,
                    fontsize=10,
                    fontweight="bold",
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")
                )

            for n, stype in t_supports.items():
                pos = t_nodes[n]

                if "Pinned" in stype:
                    ax.plot(
                        pos[0],
                        pos[1] - (s_scale * 0.2),
                        marker="^",
                        color="#16A34A",
                        markersize=14,
                        zorder=3
                    )
                elif "Roller Y" in stype:
                    ax.plot(
                        pos[0],
                        pos[1] - (s_scale * 0.2),
                        marker="o",
                        color="#16A34A",
                        markersize=12,
                        zorder=3
                    )
                elif "Roller X" in stype:
                    ax.plot(
                        pos[0] - (s_scale * 0.2),
                        pos[1],
                        marker="o",
                        color="#16A34A",
                        markersize=12,
                        zorder=3
                    )

            for n, (fx, fy) in t_loads.items():
                pos = t_nodes[n]

                if abs(fx) > 0.01:
                    offset = -s_scale if fx > 0 else s_scale

                    ax.annotate(
                        "",
                        xy=(pos[0], pos[1]),
                        xytext=(pos[0] + offset, pos[1]),
                        arrowprops=dict(
                            facecolor="#F59E0B",
                            edgecolor="#F59E0B",
                            width=2,
                            headwidth=8
                        ),
                        zorder=4
                    )

                    ax.text(
                        pos[0] + offset * 1.1,
                        pos[1],
                        f"{abs(fx)} kN",
                        color="#F59E0B",
                        fontweight="bold",
                        ha="center"
                    )

                if abs(fy) > 0.01:
                    offset = s_scale if fy < 0 else -s_scale

                    ax.annotate(
                        "",
                        xy=(pos[0], pos[1]),
                        xytext=(pos[0], pos[1] + offset),
                        arrowprops=dict(
                            facecolor="#F59E0B",
                            edgecolor="#F59E0B",
                            width=2,
                            headwidth=8
                        ),
                        zorder=4
                    )

                    ax.text(
                        pos[0],
                        pos[1] + offset * 1.1,
                        f"{abs(fy)} kN",
                        color="#F59E0B",
                        fontweight="bold",
                        ha="center"
                    )

            for name, pos in t_nodes.items():
                ax.scatter(
                    pos[0],
                    pos[1],
                    color="white",
                    edgecolors="#1E293B",
                    s=300,
                    zorder=5
                )

                ax.text(
                    pos[0],
                    pos[1],
                    name,
                    color="#1E293B",
                    ha="center",
                    va="center",
                    fontweight="bold",
                    zorder=6
                )

            ax.set_aspect("equal")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.set_title(
                "Truss Model, Loads, Supports and Internal Forces",
                fontweight="bold",
                color="#1E293B"
            )

            fig.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100)
            plt.close(fig)

            img_b64 = base64.b64encode(buf.getvalue()).decode()

            current_result["title"] = f"تحليل جملون ({len(t_nodes)} عقد و {len(t_members)} أعضاء)"
            current_result["text"] = res_str
            current_result["img_b64"] = img_b64

            t_chart_container.content = ft.Image(
                src=f"data:image/png;base64,{img_b64}",
                fit="contain"
            )

            page.update()

        except Exception as ex:
            t_report_area.value = f"⚠️ خطأ بالتحليل:\n{str(ex)}"
            page.update()

    truss_content = ft.Column([
        create_card(
            "0. خصائص المادة والمقطع",
            "straighten",
            ft.Column([
                ft.Row([t_E_input, t_A_input]),
                ft.Row([
                    ft.ElevatedButton(
                        "مسح المشروع بالكامل",
                        icon="delete",
                        on_click=t_reset_project,
                        bgcolor="#EF4444",
                        color="white"
                    )
                ])
            ])
        ),

        create_card(
            "1. العقد (Nodes)",
            "scatter_plot",
            ft.Column([
                ft.Row([
                    t_node_name_in,
                    t_node_x_in,
                    t_node_y_in,
                    ft.ElevatedButton(
                        "إضافة",
                        icon="add",
                        on_click=t_add_node,
                        bgcolor="#3B82F6",
                        color="white"
                    ),
                    ft.ElevatedButton(
                        "حذف",
                        icon="delete",
                        on_click=t_del_node,
                        bgcolor="#EF4444",
                        color="white"
                    )
                ]),
                t_nodes_text
            ])
        ),

        create_card(
            "2. الأعضاء (Members)",
            "timeline",
            ft.Column([
                ft.Row([
                    t_m_node1,
                    t_m_node2,
                    ft.ElevatedButton(
                        "ربط",
                        icon="link",
                        on_click=t_add_member,
                        bgcolor="#3B82F6",
                        color="white"
                    ),
                    ft.ElevatedButton(
                        "حذف",
                        icon="delete",
                        on_click=t_del_member,
                        bgcolor="#EF4444",
                        color="white"
                    )
                ]),
                t_members_text
            ])
        ),

        create_card(
            "3. المساند (Supports)",
            "foundation",
            ft.Column([
                ft.Row([
                    ft.Icon("foundation", color="#94A3B8"),
                    t_s_node,
                    t_s_type,
                    ft.ElevatedButton(
                        "تثبيت",
                        icon="push_pin",
                        on_click=t_add_support,
                        bgcolor="#3B82F6",
                        color="white"
                    ),
                    ft.ElevatedButton(
                        "حذف",
                        icon="delete",
                        on_click=t_del_support,
                        bgcolor="#EF4444",
                        color="white"
                    )
                ]),
                t_supports_text
            ])
        ),

        create_card(
            "4. الأحمال (Loads)",
            "fitness_center",
            ft.Column([
                ft.Row([
                    ft.Icon("arrow_downward", color="#94A3B8"),
                    t_l_node,
                    t_l_fx,
                    t_l_fy,
                    ft.ElevatedButton(
                        "تسليط",
                        icon="add_box",
                        on_click=t_add_load,
                        bgcolor="#3B82F6",
                        color="white"
                    ),
                    ft.ElevatedButton(
                        "حذف",
                        icon="delete",
                        on_click=t_del_load,
                        bgcolor="#EF4444",
                        color="white"
                    )
                ]),
                t_loads_text
            ])
        ),

        ft.Row([
            ft.ElevatedButton(
                "تشغيل تحليل الجملون",
                icon="play_arrow",
                on_click=run_truss_analysis,
                bgcolor="#3B82F6",
                color="white",
                height=45,
                width=250
            )
        ], alignment=ft.MainAxisAlignment.CENTER),

        create_card(
            "التقرير والنتيجة",
            "analytics",
            ft.Row(
                [t_report_area, t_chart_container],
                vertical_alignment=ft.CrossAxisAlignment.START
            ),
            extra_control=btn_save_truss
        )
    ], scroll="auto", visible=False, expand=True)

    # ==========================================
    # التنقل
    # ==========================================
    active_content = ft.Container(content=beam_content, expand=True)

    def switch_tab(view):
        beam_content.visible = (view == "beams")
        truss_content.visible = (view == "trusses")
        reports_content.visible = (view == "reports")

        if view == "beams":
            active_content.content = beam_content
        elif view == "trusses":
            active_content.content = truss_content
        else:
            active_content.content = reports_content

        btn_nav_beams.bgcolor = "#3B82F6" if view == "beams" else "transparent"
        btn_nav_beams.content.controls[0].color = "white" if view == "beams" else "#94A3B8"
        btn_nav_beams.content.controls[1].color = "white" if view == "beams" else "#94A3B8"

        btn_nav_trusses.bgcolor = "#3B82F6" if view == "trusses" else "transparent"
        btn_nav_trusses.content.controls[0].color = "white" if view == "trusses" else "#94A3B8"
        btn_nav_trusses.content.controls[1].color = "white" if view == "trusses" else "#94A3B8"

        btn_nav_reports.bgcolor = "#3B82F6" if view == "reports" else "transparent"
        btn_nav_reports.content.controls[0].color = "white" if view == "reports" else "#94A3B8"
        btn_nav_reports.content.controls[1].color = "white" if view == "reports" else "#94A3B8"

        page.update()

    def nav_item(text, icon_name, on_click, is_active=False):
        color = "white" if is_active else "#94A3B8"
        bg = "#3B82F6" if is_active else "transparent"

        return ft.Container(
            content=ft.Row([
                ft.Text(text, color=color, weight="bold", expand=1, text_align="right"),
                ft.Icon(icon_name, color=color)
            ]),
            bgcolor=bg,
            padding=12,
            border_radius=8,
            ink=True,
            on_click=on_click,
            margin=ft.margin.only(bottom=5)
        )

    btn_nav_beams = nav_item(
        "تحليل العتبات",
        "architecture",
        lambda e: switch_tab("beams"),
        True
    )

    btn_nav_trusses = nav_item(
        "تحليل الجملونات",
        "change_history",
        lambda e: switch_tab("trusses"),
        False
    )

    btn_nav_reports = nav_item(
        "سجل التقارير",
        "history",
        lambda e: switch_tab("reports"),
        False
    )

    sidebar = ft.Container(
        width=250,
        bgcolor="#0F172A",
        padding=20,
        content=ft.Column([
            ft.Row([
                ft.Text("الحزمة الإنشائية", color="white", weight="bold", size=18),
                ft.Icon("engineering", color="#3B82F6")
            ], alignment=ft.MainAxisAlignment.END),

            ft.Divider(color="#334155", height=30),

            btn_nav_beams,
            btn_nav_trusses,

            ft.Divider(color="#334155", height=30),

            btn_nav_reports,
            nav_item("الإعدادات", "settings", None)
        ])
    )

    top_header = ft.Container(
        content=ft.Row([
            ft.Row([
                ft.Text("المهندس أحمد لطيف", weight="bold", color="#1E293B", size=16),
                ft.Icon("account_circle", color="#94A3B8", size=30)
            ]),

            ft.Text(
                "المحلل الإنشائي الشامل - إصدار الماستر",
                weight="bold",
                size=18,
                color="#1E293B"
            )
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN),

        padding=ft.padding.only(bottom=20)
    )

    main_area = ft.Container(
        content=ft.Column([top_header, active_content], expand=True),
        expand=True,
        padding=30
    )

    layout = ft.Row([main_area, sidebar], expand=True, spacing=0)

    page.add(layout)


# ==========================================
# تشغيل التطبيق على Railway
# ==========================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))

    ft.app(
        target=main,
        view=ft.AppView.WEB_BROWSER,
        host="0.0.0.0",
        port=port
    )
