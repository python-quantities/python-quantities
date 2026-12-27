"""
"""

import ast
import re


class UnitRegistry:
    # Note that this structure ensures that UnitRegistry behaves as a singleton

    class __Registry:

        __shared_state = {}
        whitelist = (
            ast.Expression,
            ast.Constant,
            ast.Name,
            ast.Load,
            ast.BinOp,
            ast.UnaryOp,
            ast.operator,
            ast.unaryop,
        )

        def __init__(self):
            self.__dict__ = self.__shared_state
            self.__context = {}

        def _is_valid_node(self, node):
            if not isinstance(node, self.whitelist):
                return False
            if isinstance(node, ast.Constant):
                return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
            return True

        def __getitem__(self, string):
            # This approach to avoiding arbitrary evaluation of code is based on https://stackoverflow.com/a/11952618
            # by https://stackoverflow.com/users/567292/ecatmur
            stripped_string = string.strip()  # discard leading or trailing spaces before parsing
            try:
                tree = ast.parse(stripped_string, mode="eval")
            except SyntaxError:
                raise LookupError(f'Unable to parse units: "{string}"')
            valid = all(self._is_valid_node(node) for node in ast.walk(tree))
            if valid:
                try:
                    item = eval(
                        compile(tree, filename="", mode="eval"),
                        {"__builtins__": {}},
                        self.__context,
                    )
                except NameError:
                    raise LookupError(f'Unable to parse units: "{string}"')
                else:
                    return item
            else:
                # could return self['UnitQuantity'](string)
                raise LookupError(f'Unable to parse units: "{string}"')

        def __setitem__(self, string, val):
            assert isinstance(string, str)
            try:
                assert string not in self.__context
            except AssertionError:
                if val == self.__context[string]:
                    return
                raise KeyError(
                    f'{string} has already been registered for {self.__context[string]}'
                )
            self.__context[string] = val

    __regex = re.compile(r'([A-Za-z])\.([A-Za-z])')
    __registry = __Registry()

    def __getattr__(self, attr):
        return getattr(self.__registry, attr)

    def __setitem__(self, label, value):
        self.__registry.__setitem__(label, value)

    def __getitem__(self, label):
        """Parses a string description of a unit e.g., 'g/cc'"""
        if not isinstance(label, str):
            raise TypeError(f'unit label must be a str, got {type(label).__name__}')

        label = self.__regex.sub(
            r"\g<1>*\g<2>", label.replace('^', '**').replace('·', '*'))

        # make sure we can parse the label ....
        if label == '':
            label = 'dimensionless'
        if "%" in label:
            label = label.replace("%", "percent")
        if label.lower() == "in":
            label = "inch"

        return self.__registry[label]

unit_registry = UnitRegistry()
