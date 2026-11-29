function [status, out] = run_girf_rosette(opts)
%RUN_GIRF_ROSETTE  Run the rosette GIRF python code (run.py) through pixi.
%
%   run_girf_rosette()                          % all defaults
%   run_girf_rosette(RepoDir="C:\code\GIRF_application", ...
%                    GirfDir="C:\data\girf_output", ...
%                    NumShots=32, Turns=1, PlotOver=true, Pad=5000)
%
%   If pixi is not installed, it is found on disk, added to MATLAB's PATH,
%   or (InstallPixi=true) installed with the official installer.
%
%   Name-value options (defaults in brackets)
%     RepoDir     folder with run.py and pixi.toml          [folder of this .m file]
%     GirfDir     folder holding the x/, y/, z/ GIRF files   ["girf_output"]
%     OutDir      folder where the CSV/PNG files are written [RepoDir]
%     NumShots    number of shots                            [12]
%     Turns       turns plotted per shot                     [1]
%     PlotOver    overlay nominal+GIRF of all shots          [true]
%     GShot       shot (= one TR) used in the gradient plot  [0]
%     GZoom       zoom window of the gradient plot, ms       [4]
%     Pad         samples of padding per side, 0 = off       [0]
%     Save        also save the figures as PNG               [false]
%     Backend     matplotlib backend, "" = auto-pick         [""]
%     Larmor      Larmor frequency, MHz                      [298.042]
%     B0          field strength, T                          [7.0]
%     InstallPixi install pixi if it cannot be found         [true]
%     Wait        block MATLAB until the python run ends     [true]

arguments
    opts.RepoDir     (1,1) string = ""
    opts.GirfDir     (1,1) string = "girf_output"
    opts.OutDir      (1,1) string = ""
    opts.NumShots    (1,1) double {mustBeInteger, mustBePositive} = 32
    opts.Turns       (1,1) double {mustBeInteger, mustBePositive} = 1
    opts.PlotOver    (1,1) logical = true
    opts.GShot       (1,1) double {mustBeInteger, mustBeNonnegative} = 0
    opts.GZoom       (1,1) double {mustBePositive} = 4
    opts.Pad         (1,1) double {mustBeInteger, mustBeNonnegative} = 0
    opts.Save        (1,1) logical = false
    opts.Backend     (1,1) string = ""
    opts.Larmor      (1,1) double {mustBePositive} = 298.042
    opts.B0          (1,1) double {mustBePositive} = 7.0
    opts.InstallPixi (1,1) logical = true
    opts.Wait        (1,1) logical = true
end

% ---- folders ----
repo = char(opts.RepoDir);
if isempty(repo), repo = fileparts(mfilename('fullpath')); end
repo = absPath(repo);
manifest = fullfile(repo, 'pixi.toml');
runpy    = fullfile(repo, 'run.py');
if ~isfile(manifest) || ~isfile(runpy)
    error('run_girf_rosette:repo', 'pixi.toml / run.py not found in "%s". Set RepoDir.', repo);
end
outdir = char(opts.OutDir);
if isempty(outdir), outdir = repo; end
if ~isfolder(outdir), mkdir(outdir); end
outdir = absPath(outdir);
girfdir = absPath(char(opts.GirfDir));   % made absolute so it survives the folder change

% ---- pixi ----
pixi = findPixi(opts.InstallPixi);

% ---- arguments for run.py ----
tf = @(b) char(string(logical(b)));      % "true" / "false"
args = sprintf([' --girf_dir "%s" --numshots %d --turns %d --plotover %s' ...
                ' --gshot %d --gzoom %.10g --pad %d --save %s' ...
                ' --larmor %.10g --b0 %.10g'], ...
    girfdir, opts.NumShots, opts.Turns, tf(opts.PlotOver), ...
    opts.GShot, opts.GZoom, opts.Pad, tf(opts.Save), opts.Larmor, opts.B0);
if strlength(opts.Backend) > 0
    args = [args sprintf(' --backend %s', opts.Backend)];
end

cmd = sprintf('"%s" run --manifest-path "%s" python "%s"%s', pixi, manifest, runpy, args);
if isunix
    cmd = ['env -u LD_LIBRARY_PATH -u LD_PRELOAD ' cmd];   % keep MATLAB's libs out of python
end

% ---- run (in OutDir, so the CSV/PNG files land there) ----
oldDir = pwd; restore = onCleanup(@() cd(oldDir));
cd(outdir);
fprintf('> %s\n', cmd);
if opts.Wait
    [status, out] = system(cmd, '-echo');
else
    if ispc, bg = ['start "" ' cmd]; else, bg = [cmd ' &']; end
    [status, out] = system(bg);
end
if status ~= 0 && opts.Wait
    warning('run_girf_rosette:failed', 'pixi/python exited with status %d (see output above).', status);
end
end

% =====================================================================
function p = absPath(p)
% absolute path; works for files/folders that exist, otherwise joins with pwd
[ok, info] = fileattrib(p);
if ok
    p = info.Name;
elseif ~(startsWith(p, filesep) || ~isempty(regexp(p, '^[A-Za-z]:[\\/]', 'once')))
    p = fullfile(pwd, p);
end
end

function p = findPixi(doInstall)
% Locate pixi, add it to MATLAB's PATH, install it if requested.
if ispc, home = getenv('USERPROFILE'); else, home = getenv('HOME'); end
binDir = fullfile(home, '.pixi', 'bin');

p = lookup();
if ~isempty(p), return; end

if isfolder(binDir)                         % installed but not on MATLAB's PATH
    addToPath(binDir); p = lookup();
    if ~isempty(p), return; end
end

if ~doInstall
    error('run_girf_rosette:pixi', ...
        ['pixi not found. Install it from https://pixi.sh or call with InstallPixi=true.']);
end

fprintf('pixi not found - installing it with the official installer...\n');
if ispc
    cmd = 'powershell -NoProfile -ExecutionPolicy ByPass -Command "irm -useb https://pixi.sh/install.ps1 | iex"';
else
    cmd = 'env -u LD_LIBRARY_PATH -u LD_PRELOAD sh -c "curl -fsSL https://pixi.sh/install.sh | bash"';
end
[st, msg] = system(cmd, '-echo');
if st ~= 0
    error('run_girf_rosette:pixi', 'pixi installation failed:\n%s', msg);
end
addToPath(binDir); p = lookup();
if isempty(p)
    error('run_girf_rosette:pixi', 'pixi was installed but could not be found in "%s".', binDir);
end
end

function p = lookup()
if ispc, q = 'where pixi'; else, q = 'which pixi'; end
[s, o] = system(q);
p = '';
if s == 0
    lines = splitlines(strtrim(o));
    p = strtrim(lines{1});
end
end

function addToPath(d)
cur = getenv('PATH');
if ~contains(cur, d), setenv('PATH', [d pathsep cur]); end
end
