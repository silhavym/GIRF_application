
function run_girf_rosette(varargin)
%RUN_GIRF_ROSETTE Run the GIRF rosette reconstruction from MATLAB.
%
% Example:
%   run_girf_rosette('GirfDir', 'girf_output', ...
%                    'NumShots', 32, 'Pad', 5000, 'Save', true)
%
% Options:
%   RepoDir   - Repository directory (default: directory containing this file)
%   GirfDir   - GIRF data directory (relative to RepoDir or absolute)
%   OutDir    - Output directory (default: current MATLAB directory)
%   NumShots  - Number of shots (default: 32)
%   Turns     - Number of turns
%   PlotOver  - Plot overlay (default: false)
%   GShot     - Gradient shot to plot
%   GZoom     - Gradient zoom
%   Pad       - Padding value
%   Save      - Save output (default: false)
%   Backend   - Plot backend

p = inputParser;

thisFile = mfilename('fullpath');
defaultRepo = fileparts(thisFile);

addParameter(p, 'RepoDir', defaultRepo, ...
    @(x) ischar(x) || isstring(x));

addParameter(p, 'GirfDir', '', ...
    @(x) ischar(x) || isstring(x));

addParameter(p, 'OutDir', pwd, ...
    @(x) ischar(x) || isstring(x));

addParameter(p, 'NumShots', 32, ...
    @(x) isnumeric(x) && isscalar(x) && x > 0);

addParameter(p, 'Turns', [], ...
    @(x) isempty(x) || (isnumeric(x) && isscalar(x)));

addParameter(p, 'PlotOver', false, ...
    @(x) islogical(x) || isnumeric(x));

addParameter(p, 'GShot', [], ...
    @(x) isempty(x) || (isnumeric(x) && isscalar(x)));

addParameter(p, 'GZoom', [], ...
    @(x) isempty(x) || (isnumeric(x) && isscalar(x)));

addParameter(p, 'Pad', [], ...
    @(x) isempty(x) || (isnumeric(x) && isscalar(x)));

addParameter(p, 'Save', false, ...
    @(x) islogical(x) || isnumeric(x));

addParameter(p, 'Backend', '', ...
    @(x) ischar(x) || isstring(x));

parse(p, varargin{:});
opts = p.Results;

% Resolve repository path
repo = char(string(opts.RepoDir));
if ~isAbsolute(repo)
    repo = fullfile(pwd, repo);
end

% Resolve GIRF path (no folder-content checks)
girf = char(string(opts.GirfDir));
if ~isempty(girf) && ~isAbsolute(girf)
    girf = fullfile(repo, girf);
end

% Resolve output path
outDir = char(string(opts.OutDir));
if ~isAbsolute(outDir)
    outDir = fullfile(pwd, outDir);
end

% Check that the Python entry point exists
pythonScript = fullfile(repo, 'run.py');
pixiManifest = fullfile(repo, 'pixi.toml');

if ~isfile(pythonScript)
    error('Could not find run.py in repository: %s', repo);
end

if ~isfile(pixiManifest)
    error('Could not find pixi.toml in repository: %s', repo);
end

% Find Pixi executable
if ispc
    [status, pixiPath] = system('where pixi');
else
    [status, pixiPath] = system('which pixi');
end

if status ~= 0
    error(['Pixi was not found. Install Pixi and ensure that ', ...
           'it is available on your system PATH.']);
end

pixiPath = strtrim(pixiPath);
pixiPath = strsplit(pixiPath, newline);
pixiPath = strtrim(pixiPath{1});

% Construct Python command
args = {};

if ~isempty(girf)
    args{end+1} = '--girf';
    args{end+1} = girf;
end

args{end+1} = '--numshots';
args{end+1} = num2str(opts.NumShots);

if ~isempty(opts.Turns)
    args{end+1} = '--turns';
    args{end+1} = num2str(opts.Turns);
end

args{end+1} = '--plot_over';
args{end+1} = boolstr(opts.PlotOver);

if ~isempty(opts.GShot)
    args{end+1} = '--gshot';
    args{end+1} = num2str(opts.GShot);
end

if ~isempty(opts.GZoom)
    args{end+1} = '--gzoom';
    args{end+1} = num2str(opts.GZoom);
end

if ~isempty(opts.Pad)
    args{end+1} = '--pad';
    args{end+1} = num2str(opts.Pad);
end

args{end+1} = '--save';
args{end+1} = boolstr(opts.Save);

if ~isempty(opts.Backend)
    args{end+1} = '--backend';
    args{end+1} = char(string(opts.Backend));
end

% Quote arguments for system command
quotedArgs = cellfun(@(x) ['"' char(string(x)) '"'], ...
    args, 'UniformOutput', false);

command = sprintf('"%s" run --manifest-path "%s" python "%s"', ...
    pixiPath, pixiManifest, pythonScript);

if ~isempty(quotedArgs)
    command = [command ' ' strjoin(quotedArgs, ' ')];
end

% Run from output directory
if ~isfolder(outDir)
    mkdir(outDir);
end

oldDir = pwd;
cleanup = onCleanup(@() cd(oldDir));

cd(outDir);

% Avoid inherited library conflicts on Linux
if isunix
    setenv('LD_LIBRARY_PATH', '');
    setenv('LD_PRELOAD', '');
end

fprintf('Running GIRF reconstruction...\n');
fprintf('Repository: %s\n', repo);
fprintf('GIRF data:  %s\n', girf);
fprintf('Output:     %s\n\n', outDir);

fprintf('Command:\n%s\n\n', command);

[status, output] = system(command);

fprintf('%s\n', output);

if status ~= 0
    error('GIRF reconstruction failed with exit code %d.', status);
end

fprintf('\nGIRF reconstruction completed successfully.\n');

end


function out = boolstr(value)
    if logical(value)
        out = 'true';
    else
        out = 'false';
    end
end


function tf = isAbsolute(path)
    path = char(string(path));

    if ispc
        tf = startsWith(path, '\\') || ...
             (numel(path) >= 2 && path(2) == ':');
    else
        tf = startsWith(path, '/');
    end
end
