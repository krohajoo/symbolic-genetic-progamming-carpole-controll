import random
import copy


def tree_depth(tree):
    """Return the maximum depth of a node tree."""
    if not tree.children:
        return 0
    return 1 + max(tree_depth(child) for child in tree.children)


class SymbolicTree:
    """Randomly generated symbolic expression tree.

    The tree is built from function node constructors F and terminal node
    constructors T. Its depth is bounded by max_depth, and the final expression
    value is scaled by root_weight.
    """
    def __init__(self, F, T, max_depth=3, probs=None, seed=None, root_weight=1.0):
        self.rng = random.Random(seed)

        self.F = F
        self.T = T
        self.max_depth = max_depth
        self.root_weight = float(root_weight)

        self.probs = probs if probs is not None else [1.0 for _ in range(self.max_depth)]
        if len(self.probs) < self.max_depth:
            raise ValueError("probs must have length >= max_depth")

        self.tree = self._init()

    def eval(self, s):
        return self.tree.eval(s)
    
    def depth(self, tree=None):
        tree = self.tree if tree is None else tree
        if not tree.children:
            return 0
        return 1 + max(self.depth(child) for child in tree.children)

    def size(self, tree=None):
        tree = self.tree if tree is None else tree
        return 1 + sum(self.size(child) for child in tree.children)

    def _choice(self, seq):
        return seq[self.rng.randrange(len(seq))]

    def _sample_T(self):
        return self._choice(self.T).create(self.rng)

    def _sample_F(self):
        return self._choice(self.F).create(self.rng)
    
    def clone(self):
        return copy.deepcopy(self)

    def eval(self, s):
        return self.root_weight * self.tree.eval(s)

    def _init(self):
        def next_free_node(tree, depth=0):
            if len(tree.children) < tree.arity:
                return depth, tree
            for child in tree.children:
                res = next_free_node(child, depth + 1)
                if res is not None:
                    return res
            return None

        tree = self._sample_F()

        while True:
            _next = next_free_node(tree)
            if _next is None:
                break

            _depth, _curr = _next
            remaining = _curr.arity - len(_curr.children)
            if remaining <= 0:
                continue

            for _ in range(remaining):
                if _depth >= self.max_depth - 1:
                    _curr.children.append(self._sample_T())
                else:
                    if self.rng.random() < self.probs[_depth]:
                        _curr.children.append(self._sample_F())
                    else:
                        _curr.children.append(self._sample_T())

        return tree

    def enumerate_with_parents(self, tree=None, enumeration=None, depth=0, include_root=False):
        tree = self.tree if tree is None else tree
        enumeration = [] if enumeration is None else enumeration

        if include_root and depth == 0:
            enumeration.append((None, None, tree, 0))

        for i, child in enumerate(tree.children):
            child_depth = depth + 1
            enumeration.append((tree, i, child, child_depth))
            self.enumerate_with_parents(child, enumeration, child_depth, include_root=False)

        return enumeration
    
    def get_nodes(self, tree=None, out=None):
        tree = self.tree if tree is None else tree
        out = [] if out is None else out

        out.append(tree)
        for child in tree.children:
            self.get_nodes(child, out)

        return out

    def get_nodes_with_depth(self, tree=None, out=None, depth=0):
        tree = self.tree if tree is None else tree
        out = [] if out is None else out

        out.append((tree, depth))
        for child in tree.children:
            self.get_nodes_with_depth(child, out, depth + 1)

        return out

    def get_nodes_by_type(self, node_type, tree=None, out=None):
        tree = self.tree if tree is None else tree
        out = [] if out is None else out

        if isinstance(tree, node_type):
            out.append(tree)

        for child in tree.children:
            self.get_nodes_by_type(node_type, child, out)

        return out

    def get_nodes_by_type_with_depth(self, node_type, tree=None, out=None, depth=0):
        tree = self.tree if tree is None else tree
        out = [] if out is None else out

        if isinstance(tree, node_type):
            out.append((tree, depth))

        for child in tree.children:
            self.get_nodes_by_type_with_depth(node_type, child, out, depth + 1)

        return out

    def get_subtree(self, ref):
        if ref is None:
            return self.tree
        parent, child_index, node, depth = ref
        if parent is None:
            return self.tree
        return parent.children[child_index]

    def set_subtree(self, ref, new_subtree):
        if ref is None:
            self.tree = new_subtree
            return

        parent, child_index, node, depth = ref
        if parent is None:
            self.tree = new_subtree
            return

        parent.children[child_index] = new_subtree

    def replace_subtree(self, include_root=False, max_tries=50):
        refs = self.enumerate_with_parents(include_root=include_root)
        if not refs:
            return False

        for _ in range(max_tries):
            ref = self.rng.choice(refs)
            parent, child_index, node, ins_depth = ref

            remaining = self.max_depth - ins_depth
            if remaining <= 0:
                continue

            new_subtree = self.generate_subtree(max_depth_remaining=remaining, depth_from_here=0, global_depth=ins_depth)
            self.set_subtree(ref, new_subtree)
            return True

        return False
    
    def generate_subtree(self, max_depth_remaining, depth_from_here=0, global_depth=0):
        if max_depth_remaining <= 0 or depth_from_here >= max_depth_remaining:
            return self._sample_T()

        p = self.probs[min(global_depth, len(self.probs) - 1)]
        if self.rng.random() < p:
            node = self._sample_F()
            for _ in range(node.arity):
                node.children.append(
                    self.generate_subtree(max_depth_remaining, depth_from_here + 1, global_depth + 1)
                )
            return node

        return self._sample_T()

    def sample_subtree_ref(self, include_root=False):
        refs = self.enumerate_with_parents(include_root=include_root)
        return self.rng.choice(refs) if refs else None
    
    def canonicalize(self, canonicalize_fn):
        root, factor = canonicalize_fn(self.tree)
        self.tree = root
        self.root_weight *= factor
        return self
    
    def __str__(self):
        if abs(self.root_weight - 1.0) < 1e-12:
            return str(self.tree)
        return f"{self.root_weight:.6g}*{self.tree}"