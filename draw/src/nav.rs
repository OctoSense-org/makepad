#![allow(dead_code)]
use {
    crate::{
        cx_draw::CxDraw, makepad_platform::Area, makepad_platform::Cx,
        makepad_platform::DrawListId, makepad_platform::Inset, makepad_platform::Rect,
    },
    std::cell::RefCell,
    std::rc::Rc,
};

#[derive(Default)]
pub struct CxNavTree {
    nav_lists: Vec<CxNavList>,
    /// Draw lists that keep Tab inside themselves while they are drawn (an
    /// open modal): the last one reachable from the root holds the focus.
    traps: Vec<DrawListId>,
    group: u64,
}

#[derive(Clone)]
pub struct CxNavTreeRc(pub Rc<RefCell<CxNavTree>>);

#[derive(Debug, Default, Clone)]
pub struct CxNavList {
    pub nav_list: Vec<NavItem>,
}

impl std::ops::Index<DrawListId> for CxNavTree {
    type Output = CxNavList;
    fn index(&self, index: DrawListId) -> &Self::Output {
        &self.nav_lists[index.index()]
    }
}

impl std::ops::IndexMut<DrawListId> for CxNavTree {
    fn index_mut(&mut self, index: DrawListId) -> &mut Self::Output {
        &mut self.nav_lists[index.index()]
    }
}

#[derive(Debug, Clone)]
pub enum NavOrder {
    Default,
    Top(u64),
    Middle(u64),
    Bottom(u64),
}

#[derive(Debug, Clone)]
pub struct NavStop {
    pub role: NavRole,
    pub order: NavOrder,
    pub margin: Inset,
    pub area: Area,
    /// What this stop was drawn inside: Tab stays in one app, in one sheet.
    pub group: u64,
}

#[derive(Debug, Clone)]
pub enum NavItem {
    Child(DrawListId),
    Stop(NavStop),
    BeginScroll(Area),
    EndScroll(Area),
}

#[derive(Debug, Clone)]
pub enum NavRole {
    TextInput,
    DropDown,
    Slider,
    /// A button or a checkbox: nothing shows it holding the keyboard, so Tab goes past it.
    Control,
    /// An editing surface or a web page: Tab can arrive here, and here it is the surface's own key.
    Editor,
}

/// Where Tab takes the keyboard.
pub struct NavTarget {
    pub area: Area,
    pub scroll_stack: Vec<Area>,
    /// A field, whose words are selected when Tab arrives; not an editor.
    pub field: bool,
}

/// Stops in reading order: rows from the top, each from the left. The order they
/// were drawn in won't do: a `Fill` is drawn after the `Fit` to its right.
fn reading_order(rects: &[Rect]) -> Vec<usize> {
    const SAME_ROW: f64 = 12.0;
    let centre = |i: usize| rects[i].pos.y + rects[i].size.y * 0.5;
    let mut by_y: Vec<usize> = (0..rects.len()).collect();
    by_y.sort_by(|&a, &b| centre(a).total_cmp(&centre(b)));
    let mut order = Vec::with_capacity(rects.len());
    let mut start = 0;
    while start < by_y.len() {
        let top = centre(by_y[start]);
        let mut end = start + 1;
        while end < by_y.len() && centre(by_y[end]) - top < SAME_ROW {
            end += 1;
        }
        let row = &mut by_y[start..end];
        row.sort_by(|&a, &b| rects[a].pos.x.total_cmp(&rects[b].pos.x));
        order.extend_from_slice(row);
        start = end;
    }
    order
}

impl<'a> CxDraw<'a> {
    pub fn lazy_construct_nav_tree(cx: &mut Cx) {
        // ok lets fetch/instance our CxFontsAtlasRc
        if !cx.has_global::<CxNavTreeRc>() {
            cx.set_global(CxNavTreeRc(Rc::new(RefCell::new(CxNavTree::default()))));
        }
    }

    pub fn iterate_nav_stops<F>(
        cx: &mut Cx,
        root: DrawListId,
        mut callback: F,
    ) -> Option<(Area, Vec<Area>)>
    where
        F: FnMut(&Cx, &NavStop) -> Option<Area>,
    {
        let nav_tree_rc = cx.get_global::<CxNavTreeRc>().clone();
        let nav_tree = &*nav_tree_rc.0.borrow();
        let mut scroll_stack = Vec::new();
        fn iterate_nav_stops<F>(
            cx: &Cx,
            scroll_stack: &mut Vec<Area>,
            nav_tree: &CxNavTree,
            draw_list_id: DrawListId,
            callback: &mut F,
        ) -> Option<Area>
        where
            F: FnMut(&Cx, &NavStop) -> Option<Area>,
        {
            for i in 0..nav_tree[draw_list_id].nav_list.len() {
                let nav_item = &nav_tree[draw_list_id].nav_list[i];
                match nav_item {
                    NavItem::Child(draw_list_id) => {
                        if let Some(area) =
                            iterate_nav_stops(cx, scroll_stack, nav_tree, *draw_list_id, callback)
                        {
                            return Some(area);
                        }
                    }
                    NavItem::Stop(stop) => {
                        if let Some(area) = callback(cx, stop) {
                            scroll_stack.push(area);
                            return Some(area);
                        }
                    }
                    NavItem::BeginScroll(area) => {
                        scroll_stack.push(*area);
                    }
                    NavItem::EndScroll(area) => {
                        let popped = scroll_stack.pop()?;
                        if *area != popped {
                            return None;
                        }
                    }
                }
            }
            None
        }
        iterate_nav_stops(cx, &mut scroll_stack, nav_tree, root, &mut callback)
            .map(|area| (area, scroll_stack))
    }

    /// Keep Tab inside `draw_list_id` (and what it contains) while `on`.
    pub fn set_nav_trap(cx: &mut Cx, draw_list_id: DrawListId, on: bool) {
        Self::lazy_construct_nav_tree(cx);
        let nav_tree_rc = cx.get_global::<CxNavTreeRc>().clone();
        let mut nav_tree = nav_tree_rc.0.borrow_mut();
        nav_tree.traps.retain(|id| *id != draw_list_id);
        if on {
            nav_tree.traps.push(draw_list_id);
        }
    }

    /// The tab stops Tab moves through, in order: those under the innermost
    /// trap reachable from `root` (an open modal), else all under `root`.
    pub fn nav_scope_stops(cx: &mut Cx, root: DrawListId) -> Vec<Area> {
        Self::lazy_construct_nav_tree(cx);
        let nav_tree_rc = cx.get_global::<CxNavTreeRc>().clone();
        let nav_tree = &*nav_tree_rc.0.borrow();
        fn reachable(nav_tree: &CxNavTree, id: DrawListId, found: &mut Option<DrawListId>, depth: usize) {
            if depth > 64 || id.index() >= nav_tree.nav_lists.len() {
                return;
            }
            if nav_tree.traps.contains(&id) {
                *found = Some(id);
            }
            for item in &nav_tree[id].nav_list {
                if let NavItem::Child(child) = item {
                    reachable(nav_tree, *child, found, depth + 1);
                }
            }
        }
        fn collect(nav_tree: &CxNavTree, id: DrawListId, out: &mut Vec<Area>, depth: usize) {
            if depth > 64 || id.index() >= nav_tree.nav_lists.len() {
                return;
            }
            for item in &nav_tree[id].nav_list {
                match item {
                    NavItem::Child(child) => collect(nav_tree, *child, out, depth + 1),
                    NavItem::Stop(stop) if !stop.area.is_empty() => out.push(stop.area),
                    _ => {}
                }
            }
        }
        let mut trap = None;
        reachable(nav_tree, root, &mut trap, 0);
        let mut out = Vec::new();
        collect(nav_tree, trap.unwrap_or(root), &mut out, 0);
        out

    }

    /// Whether what holds the keyboard drew itself as a control with no text of its
    /// own: a button, a checkbox, a pop-up. A Mac's Edit menu acts on the window's
    /// document then, as no field is there to take it.
    pub fn key_focus_is_control(cx: &Cx) -> bool {
        let focus = cx.key_focus();
        let Some(nav_tree_rc) = cx.get_global_ref::<CxNavTreeRc>() else { return false };
        if focus.is_empty() {
            return false;
        }
        let nav_tree = nav_tree_rc.0.borrow();
        nav_tree.nav_lists.iter().any(|list| {
            list.nav_list.iter().any(|item| {
                matches!(item, NavItem::Stop(stop) if stop.area == focus && matches!(stop.role, NavRole::Control | NavRole::DropDown))
            })
        })
    }

    /// Where Tab goes from the text field holding the keyboard: the next one of
    /// its group, going round. None when the keyboard isn't with such a field, or
    /// no other field is there to go to.
    pub fn next_field(cx: &mut Cx, root: DrawListId, backwards: bool) -> Option<NavTarget> {
        let mut group = None;
        Self::iterate_nav_stops(cx, root, |cx, stop| {
            cx.has_key_focus(stop.area).then(|| {
                group = matches!(stop.role, NavRole::TextInput).then_some(stop.group);
                stop.area
            })
        });
        let group = group?;
        let mut stops = Vec::new();
        Self::iterate_nav_stops(cx, root, |cx, stop| {
            if stop.group == group && matches!(stop.role, NavRole::TextInput | NavRole::Editor) {
                let rect = stop.area.rect(cx);
                if rect.size.x > 0.0 && rect.size.y > 0.0 {
                    stops.push((stop.area, rect, matches!(stop.role, NavRole::TextInput)));
                }
            }
            None
        });
        let rects: Vec<Rect> = stops.iter().map(|stop| stop.1).collect();
        let order = reading_order(&rects);
        let here = order.iter().position(|&i| cx.has_key_focus(stops[i].0))?;
        let next = if backwards { (here + order.len() - 1) % order.len() } else { (here + 1) % order.len() };
        if next == here {
            return None;
        }
        let (area, _, field) = stops[order[next]];
        let (area, scroll_stack) = Self::iterate_nav_stops(cx, root, |_, stop| (stop.area == area).then_some(area))?;
        Some(NavTarget { area, scroll_stack, field })
    }

    /// The group the stops drawn from now on belong to; returns the one before, to put back.
    pub fn set_nav_group(&mut self, group: u64) -> u64 {
        std::mem::replace(&mut self.nav_tree_rc.0.borrow_mut().group, group)
    }

    pub fn nav_list_clear(&mut self, draw_list_id: DrawListId) {
        let mut nav_tree = self.nav_tree_rc.0.borrow_mut();
        if draw_list_id.index() >= nav_tree.nav_lists.len() {
            nav_tree
                .nav_lists
                .resize(draw_list_id.index() + 1, Default::default());
        }
        nav_tree[draw_list_id].nav_list.clear();
    }

    pub fn nav_list_item_push(&mut self, draw_list_id: DrawListId, item: NavItem) {
        let mut nav_tree = self.nav_tree_rc.0.borrow_mut();
        nav_tree[draw_list_id].nav_list.push(item);
    }

    pub fn add_nav_stop(&mut self, area: Area, role: NavRole, margin: Inset) {
        let draw_list_id = *self.draw_list_stack.last().unwrap();
        let group = self.nav_tree_rc.0.borrow().group;
        self.nav_list_item_push(
            draw_list_id,
            NavItem::Stop(NavStop {
                role,
                area,
                order: NavOrder::Default,
                margin,
                group,
            }),
        );
    }

    pub fn add_begin_scroll(&mut self) -> NavScrollIndex {
        let mut nav_tree = self.nav_tree_rc.0.borrow_mut();
        let draw_list_id = *self.draw_list_stack.last().unwrap();
        let id = NavScrollIndex(nav_tree[draw_list_id].nav_list.len());
        nav_tree[draw_list_id]
            .nav_list
            .push(NavItem::BeginScroll(Area::Empty));
        id
    }

    pub fn add_end_scroll(&mut self, index: NavScrollIndex, area: Area) {
        let mut nav_tree = self.nav_tree_rc.0.borrow_mut();
        let draw_list_id = *self.draw_list_stack.last().unwrap();
        nav_tree[draw_list_id].nav_list[index.0] = NavItem::BeginScroll(area);
        nav_tree[draw_list_id]
            .nav_list
            .push(NavItem::EndScroll(area));
    }
}

pub struct NavScrollIndex(usize);

#[cfg(test)]
mod tests {
    use super::*;
    use makepad_platform::makepad_math::dvec2;

    fn rect(x: f64, y: f64, w: f64, h: f64) -> Rect {
        Rect { pos: dvec2(x, y), size: dvec2(w, h) }
    }

    #[test]
    fn a_row_reads_from_the_left_though_a_fill_is_drawn_last() {
        // Drawn: the port (a Fit) before the host (a Fill to its left), then the row below.
        let order = reading_order(&[rect(300.0, 10.0, 60.0, 22.0), rect(20.0, 10.0, 270.0, 22.0), rect(20.0, 50.0, 340.0, 22.0)]);
        assert_eq!(order, vec![1, 0, 2]);
    }

    #[test]
    fn rows_read_from_the_top_and_nearly_level_fields_share_one() {
        let order = reading_order(&[rect(20.0, 90.0, 100.0, 22.0), rect(200.0, 13.0, 100.0, 22.0), rect(20.0, 10.0, 100.0, 22.0)]);
        assert_eq!(order, vec![2, 1, 0]);
    }

    #[test]
    fn no_stops_reads_as_nothing() {
        assert!(reading_order(&[]).is_empty());
    }
}
