from campusfix.ui.components import floor_label


def test_floor_label():
    assert floor_label("2") == "Floor 2"
    assert floor_label("Ground") == "Ground floor"
    assert floor_label("Terrace") == "Terrace"
    assert floor_label("") == ""
