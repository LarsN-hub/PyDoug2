## 0.1.7

### Updates
* Fixed a small bug in the surface measurement widget where 0 values were returned as random values from an empty numpy array.

## 0.1.6

### Additions
* Added darkonlight theme to use dark mode UI with a white canvas if desired.
* Added delete all button to results log widget.
* Added automatic markers generation to random walker widget.
* Added 'any' option to 2D projection widget.
* Added option to correct small feature exclusion through overreach in watershed widget.

### Updates
* Fixed lazy loading for threshold calculation options.
* Fixed results log display format for iterables (i.e., non-dictionary and non-single value items).
* Fixed bug in delete all button in results log when deleting multiple results displaying numpy arrays.
* Fixed bug in mask application to normalized bulk and surface measurements.

## 0.1.5

### Additions
* Added registration widgets in "Register" tab.
* Added noise estimation widget in "Info" tab.
* Added structure tensor eigenvalues method to gradient widget in "Filter" tab.
* Added translation widget in "Transform" tab.

### Updates
* Allowed negative bounds in saturation widget.
* Changed normalization widget to use [0, 1] for floating point dtype (previously [-1, 1]) to prevent incorrect saturation upon integer format dtype conversion.
* Fixed accidental floating point conversion from input integer data types in saturation widget.
* Removed leftover debugging print statement in _tables module.
* Removed case sensitivity of category specification in register_operation decorator.
* Reorganized "Filter" tab by moving ridges up and swapping add noise to "Math" tab.
* Changed Gabor filter widget theta to accept degrees instead of radians.

## 0.1.4

### Additions
* Added round widget in "Math" tab to round values to nearest integer and return integer dtype.

### Updates
* Updated README to reflect recent changes.
* Fixed size distribution widget counting background as a label.
* Fixed missing imports in standalone build.spec file.
* Fixed bug in axial and value gradient color widgets and removed image layer output option.

## 0.1.3

### Additions
* Added image to labels and labels to image widgets in "Visualize" tab.

### Updates
* Fixed bug where boolean input images would crash watershed labeling if "Use Negative Image" was selected.
* Expanded CI tests matrix to cover python 3.12 and lower dependency versions.
* Updated third party licenses to cover 0.1.1 additions.
* Increased maximum input range for size/distance of remove objects and remove holes widgets.
* Added image vs. labels return type selection for remove objects widget.

## 0.1.2

### Additions
* Created and populated CHANGELOG.md.
* Created GitHub workflow (publish.yml) to automatically publish GitHub releases to PyPI.
* Created version checking script (scripts/check_versions.py) to validate publish workflow.

## 0.1.1

### Additions
* Calculate fractal dimension with porespy's boxcount function ("Measure" tab).
* Import additional image formats with astropy, imagecodecs, and simpleitk packages.
* Improve napari Qt performance with PyOpenGL-accelerate package.

### Updates
* Fixed bug where scikit-image's graph module (path metrics widget in "Features" tab) was not included in the standalone version by adding scikit-image's metadata to pyinstaller build.
* Fixed bug with certain tiff compression formats not importing by adding the imagecodecs package.

## 0.1.0

### First release!
