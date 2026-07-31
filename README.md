# Stellarator shape designer

A tool for playing with the shape of a fusion reactor's plasma and seeing
how much that shape matters. You drag around a set of "control points" that
define a 3D shape (like a lumpy donut), and the app tells you roughly how
well that shape would trap and confine the plasma -- some shapes are much
better than others, and the point of this tool is to build a feel for that.

It runs in your web browser, but the actual program runs on your own
computer (nothing is uploaded anywhere).

## Getting started (first time only)

You'll need a Mac or Linux machine and about 10-15 minutes. Most of that
time is just waiting for things to download and install.

**On a Windows laptop?** This app needs macOS or Linux, so you'll first
need to install WSL (Windows Subsystem for Linux, a feature built into
Windows that lets you run a real Linux environment alongside Windows) --
follow Microsoft's guide at
[learn.microsoft.com/windows/wsl/install](https://learn.microsoft.com/en-us/windows/wsl/install),
then come back here and follow the Linux steps below from inside the WSL
terminal it gives you.

**1. Open a terminal.**
- **Mac:** Press `Cmd + Space`, type `Terminal`, hit Enter.
- **Linux:** Use whatever your desktop provides (often `Ctrl + Alt + T`,
  or find "Terminal" in your application menu).

A plain window with text will open -- that's normal, that's the whole app.

**2. Check that Python is installed.** Type this and press Enter:

```
python3 --version
```

If you see something like `Python 3.12.11`, you're good, skip to step 3.
If you instead see an error like "command not found," you need to install
Python first:
- **Mac:** go to [python.org/downloads](https://www.python.org/downloads/),
  download the installer, and run it.
- **Linux:** install it with your distro's package manager, e.g.
  `sudo apt install python3 python3-venv python3-pip` (Debian/Ubuntu) or
  `sudo dnf install python3 python3-pip` (Fedora).

Then come back and try step 2 again.

**3. Go to the project folder.** Type `cd ` (with a space after it, don't
press Enter yet), then drag the `aems-gui` folder from your file manager
(Finder on Mac, or your Linux file manager) into the terminal window -- it'll
fill in the path for you. Now press Enter. If dragging doesn't work in your
setup, just type the full path by hand instead, e.g. `cd ~/Documents/aems-gui`.

**4. Set up a private Python environment for this app.** This keeps
everything the app needs separate from anything else on your computer, so
it can't interfere with other things. Type each line below and press Enter
after each one:

```
python3 -m venv .venv
source .venv/bin/activate
```

After the second line, you should see `(.venv)` appear at the start of your
terminal prompt -- that means it worked.

**5. Install everything the app needs.** Type:

```
pip install -r requirements.txt
```

This will take a few minutes -- it's downloading and building several
pieces of scientific software. Lots of text will scroll by; that's normal.
Just wait for it to finish and give you your prompt back.

If it fails partway through with an error mentioning a missing compiler:
- **Mac:** run `xcode-select --install`, then try step 5 again.
- **Linux:** install build tools with your package manager, e.g.
  `sudo apt install build-essential` (Debian/Ubuntu) or
  `sudo dnf groupinstall "Development Tools"` (Fedora), then try step 5
  again.

## Running the app

Every time you want to use the app:

**1.** Open a terminal, `cd` into the `aems-gui` folder (same trick as step 3
above), and run:

```
source .venv/bin/activate
python app.py
```

**2.** Open a web browser and go to `http://127.0.0.1:8050`.

**3.** When you're done, go back to the Terminal window and press
`Ctrl + C` to stop the app.

## How to use it

- **Click a point** on the 3D shape to select it. Sliders for that point
  appear on the right -- drag them to move the point and reshape the
  surface.
- Some points (the ones that define the central axis, and a few others)
  are always shown as sliders on the right instead, since they're awkward
  to click directly on the 3D view.
- **"Spline representation"** lets you change the basic setup of the shape
  (how many control points, how many field periods, etc.) rather than just
  moving points around. Click "Apply configuration" after changing
  anything here.
- **"Global scale"** shrinks or grows the whole shape at once (every
  distance, not the angles that describe where points sit around the
  ring) -- handy for quickly testing "what if this were a bigger/smaller
  version of the same shape" without moving every point one at a time.
- The right-hand panel can be resized -- drag its bottom-right corner.
- **"Compute confinement time"** estimates how long the plasma would stay
  confined for the *current* shape, using the sliders below it
  (`B_on_axis`, `P_ext`, `beta` -- these represent some basic operating
  choices, like how strong a magnet you're using). This is a fast, rough
  estimate; the rotational transform (`iota`) it needs isn't known exactly
  until you run a real solve (next point).
- **"Launch DESC solve"** runs an actual physics simulation of your shape
  (takes 30-90 seconds -- it's real, non-trivial computation, so this
  isn't instant). This gives you the real `iota` value and, if you check
  "Compute effective ripple" first, a more accurate confinement estimate
  too (that adds more time). If the shape is too extreme for the solve to
  work well, you'll see a warning and the estimate falls back to a neutral
  value rather than showing you a misleading number.
- Once solved, the shape is colored by magnetic field strength (`|B|`) so
  you can see how it varies over the surface.
- **The last line, `n x T x tau_E`**, is the "fusion triple product" -- a
  standard way of asking "is this good enough to actually work as a fusion
  reactor?" It's a combination of how dense the plasma is, how hot it is,
  and how long it stays confined. Green means it clears the bar (the
  "Lawson criterion"); red means it doesn't -- yet. Try different shapes
  and see what it takes to turn it green!
- **Equilibria**: save your current shape with a name, or load one back
  later (including `QA_stellarator`, a real working stellarator design
  included as an example).
- **Export STL** saves the current shape as a 3D-printable file, into an
  `exports` folder inside the `aems-gui` folder (created automatically the
  first time you export). Each export gets its own filename so earlier ones
  aren't overwritten. The status text after clicking the button shows the
  exact path it was saved to.

## For developers

`spline_model.py` wraps the underlying `SurfaceBSpline` shape and its
control points. `mesh_view.py` builds the 3D view. `vmec_export.py` and
`desc_solve.py` handle running the DESC equilibrium solve in the
background. `confinement.py` has the confinement-time physics formulas.
`equilibria_io.py` handles save/load. `stl_export.py` writes the STL file.
`app.py` ties it all together as a Dash app.
