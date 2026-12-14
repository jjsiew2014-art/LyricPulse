from __future__ import annotations

import pytest
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import QApplication, QMenu

from app.ui.theme import build_studio_qss, ensure_menu_checkmark_asset


@pytest.fixture
def menu():
    application = QApplication.instance() or QApplication([])
    widget = QMenu()
    widget.setStyleSheet(build_studio_qss())
    square = QPixmap(16, 16)
    square.fill(QColor("#FF0000"))
    icon_action = widget.addAction(QIcon(square), "                    Icon command\tCtrl+O")
    check_action = widget.addAction("                    Checked command")
    check_action.setCheckable(True)
    check_action.setChecked(True)
    group = QActionGroup(widget)
    group.setExclusive(True)
    exclusive_action = QAction("                    Exclusive command", group)
    exclusive_action.setCheckable(True)
    exclusive_action.setChecked(True)
    widget.addAction(exclusive_action)
    submenu = widget.addMenu("                    Submenu")
    submenu.addAction("Child command")
    widget.ensurePolished()
    widget.resize(widget.sizeHint())
    yield widget, icon_action, check_action, application
    widget.close()
    widget.deleteLater()
    application.processEvents()


def render_menu(widget, dpr):
    size = widget.size()
    image = QImage(round(size.width() * dpr), round(size.height() * dpr), QImage.Format.Format_RGBA8888)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.GlobalColor.transparent)
    widget.render(image)
    return image


def glyph_bounds(image, rect, dpr, predicate):
    points = []
    for y in range(round(rect.top() * dpr), round((rect.bottom() + 1) * dpr)):
        for x in range(0, min(round(40 * dpr), image.width())):
            if predicate(image.pixelColor(x, y)):
                points.append((x / dpr, y / dpr))
    assert points, "Expected a visible menu-column glyph"
    return min(x for x, _ in points), max(x for x, _ in points)


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 2.0])
def test_menu_icon_and_check_share_an_inset_column(menu, dpr):
    widget, icon_action, check_action, _ = menu
    image = render_menu(widget, dpr)
    icon = glyph_bounds(image, widget.actionGeometry(icon_action), dpr,
                        lambda c: c.red() > 220 and c.green() < 50 and c.blue() < 50)
    check = glyph_bounds(image, widget.actionGeometry(check_action), dpr,
                         lambda c: min(c.red(), c.green(), c.blue()) > 180)
    assert icon[0] >= 10, f"Icon too close to menu edge: {icon}"
    assert check[0] >= 10, f"Check too close to menu edge: {check}"
    assert abs(sum(icon) / 2 - sum(check) / 2) <= 1.5, (icon, check)
    assert widget.actionGeometry(check_action).height() <= 32


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("state", ["normal", "selected", "disabled"])
def test_menu_check_states_and_exclusive_groups(menu, dpr, state):
    widget, _, check_action, _ = menu
    if state == "selected":
        widget.setActiveAction(check_action)
    elif state == "disabled":
        check_action.setEnabled(False)
    image = render_menu(widget, dpr)
    predicate = (lambda c: min(c.red(), c.green(), c.blue()) > 180) if state != "disabled" else (
        lambda c: min(c.red(), c.green(), c.blue()) > 80 and max(c.red(), c.green(), c.blue()) < 210)
    glyph_bounds(image, widget.actionGeometry(check_action), dpr, predicate)
    exclusive = widget.actions()[2]
    assert exclusive.actionGroup().isExclusive()
    glyph_bounds(image, widget.actionGeometry(exclusive), dpr,
                 lambda c: min(c.red(), c.green(), c.blue()) > 180)
    check_action.setChecked(False)
    cleared = render_menu(widget, dpr)
    rect = widget.actionGeometry(check_action)
    assert not any(predicate(cleared.pixelColor(x, y))
                   for y in range(round(rect.top() * dpr), round((rect.bottom() + 1) * dpr))
                   for x in range(round(10 * dpr), round(28 * dpr)))


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 2.0])
@pytest.mark.parametrize("variant", ["white", "disabled"])
def test_menu_tick_is_vector_rasterized_at_native_dpi(dpr, variant):
    from PySide6.QtSvg import QSvgRenderer
    path = ensure_menu_checkmark_asset(variant)
    assert path.endswith(".svg")
    assert QSvgRenderer(path).isValid()
    pixmap = QIcon(path).pixmap(QSize(16, 16), dpr)
    assert not pixmap.isNull()
    assert pixmap.size() == QSize(round(16 * dpr), round(16 * dpr))
    assert pixmap.devicePixelRatio() == dpr
    image = pixmap.toImage()
    alphas = [image.pixelColor(x, y).alpha() for y in range(image.height()) for x in range(image.width())]
    assert any(0 < alpha < 255 for alpha in alphas), "Tick edges should be antialiased, not a jagged bitmap"
    assert max(alphas) == 255
