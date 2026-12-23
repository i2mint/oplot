# oplot.plot_mappings

Plot mappings (e.g. dicts, Series, etc.)

### Functions

| [`dict_bar_plot`](#oplot.plot_mappings.dict_bar_plot)(d[, title, figsize, ...])   | Plot a bar plot from a dictionary.   |
|--------------------------------------------------------------------------------------------|--------------------------------------|

### oplot.plot_mappings.dict_bar_plot(d, title='', figsize=(12, 5), `*`, numeric_x_axis=None, xlabel=None, ylabel=None, annotations=None, annotations_cutoff_length=None, annotations_font_size=None, annotations_font_size_width_factor=12, annotations_rotation=90)

Plot a bar plot from a dictionary.

Parameters

d
```rst
dict or pd.Series
```

: Dictionary or Series to plot.

title
```rst
str
```

: Title of the plot.

figsize
```rst
tuple
```

: Size of the plot.

numeric_x_axis
```rst
bool
```

: If True, x-axis is treated as numeric.

xlabel
```rst
str
```

: Label of the x-axis.

ylabel
```rst
str
```

: Label of the y-axis.

annotations
```rst
dict
```

: Dictionary of annotations to add to the plot.

annotations_cutoff_length
```rst
int
```

: Maximum length of annotations.

annotations_font_size
```rst
int
```

: Font size of annotations.

annotations_font_size_width_factor
```rst
float
```

: Factor to adjust font size based on bar width.

annotations_rotation
```rst
int
```

: Rotation of annotations.
