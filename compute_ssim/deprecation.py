from tensorflow.python.util import deprecation

# The following dictionary contains the removal date for deprecations
# at a given release.
REMOVAL_DATE = {
    '0.19.0': '2022-09-01',
    '0.20.0': '2022-10-01'
}

deprecated_alias = deprecation.deprecated_alias
deprecated = deprecation.deprecated
deprecated_endpoints = deprecation.deprecated_endpoints
deprecated_args = deprecation.deprecated_args
deprecated_arg_values = deprecation.deprecated_arg_values
deprecated_argument_lookup = deprecation.deprecated_argument_lookup